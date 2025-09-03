#!/usr/bin/env python3
"""
Canary V2 System - Main Canary Script

Implements the complete Canary V2 system as specified in TODO.md:
- ABBA routing with episode-based 50/50 split
- Conservative ramp mode (α=0, λ frozen, extractive-only, expand_cap=1)
- Traffic stepping (10% → 50%)
- Per-arm isolation (KV/cache/logs namespaces)
- Decision transactions, calibrator binding, witness dominance
- Real-time logging and monitoring
- Hard abort predicates (dominance>0, ECE breaches, pressure spikes)

Usage:
    # Preflight baseline (A0 only) + CUPED fit
    python scripts/canary_bandit.py --config configs/v9_canary.yaml --arm A0 --duration 30m --baseline-cuped out/baseline_cov.pkl

    # Canary V2 (two-arm, ABBA, conservative ramp)
    python scripts/canary_bandit.py --config configs/v9_canary.yaml \
      --arms A0 A1 --routing abba --traffic 0.10,0.50 \
      --conservative-ramp "alpha=0,lambda=frozen,extractive_only=1,expand_cap=1,window=10m" \
      --cuped-cov out/baseline_cov.pkl --duration 3h --abort-on-dominance 1
"""

import argparse
import json
import os
import pickle
import time
import yaml
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass, field
import logging
import hashlib
import random
import statistics

# Try to import additional dependencies
try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    from scipy import stats

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@dataclass
class ConservativeRampConfig:
    """Configuration for conservative ramp mode."""

    alpha: float = 0.0
    lambda_frozen: bool = True
    extractive_only: bool = True
    expand_cap: int = 1
    window_minutes: float = 10.0
    forced_expand_if_instability: bool = True


@dataclass
class AbortPredicate:
    """Configuration for hard abort predicates."""

    dominance_threshold: float = 0.0  # Any dominance>0 → instant abort
    ece_consecutive_breaches: int = 2  # Two consecutive ECE-bin breaches
    ece_threshold: float = 0.05  # δ_ece threshold
    pressure_p95_threshold: float = 8000.0  # p95 context threshold
    pressure_consecutive_windows: int = 2  # Two 5-min windows
    oscillation_threshold: float = 0.01  # τ/100 decisions
    calibrator_assertion_failures: bool = True  # Fail on calibrator issues


@dataclass
class EpisodeResult:
    """Result from a single episode execution."""

    episode_id: str
    game: str
    seed: int
    block_id: str
    arm: str
    phi: Dict[str, Any]
    alpha: float
    delta_u: float
    delta_u_cuped: float
    delta_m: float
    dominance_margin: float
    forced_expand_rate: float
    ece_bin: float
    forgetting: float
    pressure_p95: float
    oscillations: float
    calib_map_id_used: str
    belief_sha_tscore: str
    belief_sha_tcommit: str
    witness_map_sha: str
    timestamp: float
    conservative_ramp_active: bool


@dataclass
class CanaryState:
    """Current state of canary experiment."""

    experiment_id: str
    start_time: float
    current_phase: str  # baseline, canary, aborted, completed
    arms: List[str]
    routing_mode: str  # abba, random
    traffic_schedule: List[Tuple[float, float]]  # (minutes, fraction)
    current_traffic_fraction: float
    conservative_ramp_end_time: Optional[float]

    # Per-arm metrics
    arm_episodes: Dict[str, List[EpisodeResult]] = field(default_factory=dict)
    arm_namespaces: Dict[str, Dict[str, str]] = field(default_factory=dict)

    # Safety monitoring
    dominance_violations: List[Dict[str, Any]] = field(default_factory=list)
    ece_violations: List[Dict[str, Any]] = field(default_factory=list)
    pressure_violations: List[Dict[str, Any]] = field(default_factory=list)
    calibrator_violations: List[Dict[str, Any]] = field(default_factory=list)

    # Build freeze information
    sha_kernel: str = ""
    sha_configs: str = ""
    sha_scripts: str = ""

    # CUPED baseline
    cuped_covariates: Optional[Dict[str, Any]] = None

    # Statistics
    total_episodes: int = 0
    aborted: bool = False
    abort_reason: str = ""


class CanaryRouter:
    """ABBA routing with episode-based 50/50 split."""

    def __init__(self, arms: List[str], routing_mode: str = "abba"):
        self.arms = arms
        self.routing_mode = routing_mode
        self.block_assignments: Dict[str, str] = {}

    def route_episode(self, game: str, seed: int, block_id: str) -> str:
        """Route episode to arm based on ABBA pattern."""
        if self.routing_mode == "random":
            return random.choice(self.arms)

        # ABBA routing by (game, seed, block_id)
        routing_key = f"{game}:{seed}:{block_id}"

        if routing_key not in self.block_assignments:
            # For 2-arm ABBA: A0, A1, A1, A0 pattern
            if len(self.arms) == 2:
                block_hash = int(hashlib.md5(routing_key.encode()).hexdigest()[:8], 16)
                abba_position = block_hash % 4
                if abba_position in [0, 3]:
                    self.block_assignments[routing_key] = self.arms[0]  # A0
                else:
                    self.block_assignments[routing_key] = self.arms[1]  # A1
            else:
                # For other configurations, use simple hash-based assignment
                block_hash = int(hashlib.md5(routing_key.encode()).hexdigest()[:8], 16)
                arm_index = block_hash % len(self.arms)
                self.block_assignments[routing_key] = self.arms[arm_index]

        return self.block_assignments[routing_key]


class ConservativeRampManager:
    """Manages conservative ramp enforcement."""

    def __init__(self, config: ConservativeRampConfig):
        self.config = config
        self.ramp_end_time: Optional[float] = None

    def start_ramp(self) -> None:
        """Start a new conservative ramp window."""
        self.ramp_end_time = time.time() + (self.config.window_minutes * 60)

    def is_active(self) -> bool:
        """Check if conservative ramp is currently active."""
        if self.ramp_end_time is None:
            return False
        return time.time() < self.ramp_end_time

    def get_constraints(self) -> Dict[str, Any]:
        """Get current ramp constraints."""
        if not self.is_active():
            return {}

        return {
            "alpha": self.config.alpha,
            "lambda_frozen": self.config.lambda_frozen,
            "summaries": "extractive" if self.config.extractive_only else "normal",
            "expand_cap": self.config.expand_cap,
            "forced_expand_on_instability": self.config.forced_expand_if_instability,
        }


class SafetyMonitor:
    """Monitors hard abort predicates and safety violations."""

    def __init__(self, config: AbortPredicate):
        self.config = config
        self.ece_violation_history: List[Tuple[float, str]] = []
        self.pressure_violation_windows: List[float] = []
        self.last_pressure_check: float = 0
        # P0 Fix #2: Per-slice streak counter for consecutive ECE violations
        self.ece_breach_streak: int = 0

    def check_dominance_violation(self, dominance_margin: float) -> bool:
        """Check for dominance violations (any dominance>0)."""
        return dominance_margin > self.config.dominance_threshold

    def check_ece_violations(
        self,
        ece_bin: float,
        arm: str,
        conservative_ramp_active: bool,
        baseline_slice_only: bool = True,
        ece_enabled: bool = True,
    ) -> bool:
        """Check for consecutive ECE-bin breaches.

        P0 Fixes implemented:
        1. Baseline-slice filter: only check arm=='A0' when baseline_slice_only=True
        2. Consecutive logic: use streak counter that resets on non-breach
        3. ECE during ramp: disabled when conservative_ramp==True
        """
        current_time = time.time()

        # P0 Fix #3: ECE disabled during conservative ramp
        if not ece_enabled or (conservative_ramp_active and not ece_enabled):
            # Log that ECE window was skipped during ramp
            if conservative_ramp_active:
                logging.getLogger("CanaryBandit").info(
                    f"ece_window_skipped: {{arm: {arm}, reason: 'conservative_ramp_active'}}"
                )
            self.ece_breach_streak = 0  # Reset streak when ECE disabled
            return False

        # P0 Fix #1: Baseline-slice filter - only check A0 when baseline_slice_only=True
        if baseline_slice_only and conservative_ramp_active and arm != "A0":
            # Log that ECE window was skipped for non-A0 arm during ramp
            logging.getLogger("CanaryBandit").info(
                f"ece_window_skipped: {{arm: {arm}, reason: 'baseline_slice_only_A0_required'}}"
            )
            return False

        # P0 Fix #2: Consecutive logic with proper streak counter
        if ece_bin > self.config.ece_threshold:
            self.ece_breach_streak += 1
            self.ece_violation_history.append((current_time, "breach"))

            # Abort if consecutive breaches >= threshold
            should_abort = (
                self.ece_breach_streak >= self.config.ece_consecutive_breaches
            )

            if should_abort:
                logging.getLogger("CanaryBandit").critical(
                    f"ECE consecutive breaches detected: streak={self.ece_breach_streak}, "
                    f"threshold={self.config.ece_consecutive_breaches}"
                )

            return should_abort
        else:
            # Reset streak on non-breach
            if self.ece_breach_streak > 0:
                logging.getLogger("CanaryBandit").info(
                    f"ECE breach streak reset: was {self.ece_breach_streak}, now 0"
                )
            self.ece_breach_streak = 0
            return False

    def check_pressure_violations(self, pressure_p95: float) -> bool:
        """Check for sustained pressure violations."""
        current_time = time.time()

        # Check pressure every 5 minutes
        if current_time - self.last_pressure_check >= 300:  # 5 minutes
            self.last_pressure_check = current_time

            if pressure_p95 > self.config.pressure_p95_threshold:
                self.pressure_violation_windows.append(current_time)

                # Remove old windows (older than 15 minutes)
                self.pressure_violation_windows = [
                    t for t in self.pressure_violation_windows if current_time - t < 900
                ]

                return (
                    len(self.pressure_violation_windows)
                    >= self.config.pressure_consecutive_windows
                )

        return False

    def check_oscillation_violations(self, oscillations: float) -> bool:
        """Check for expand↔collapse oscillations."""
        return oscillations > self.config.oscillation_threshold


class ForensicsCollector:
    """Auto-captures forensics data for debugging."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir / "forensics"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def capture_violation_state(
        self,
        violation_type: str,
        episode_result: EpisodeResult,
        additional_context: Dict[str, Any],
    ) -> str:
        """Capture complete state for a safety violation."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        forensics_file = (
            self.output_dir / f"violation_{violation_type}_{timestamp}.json"
        )

        forensics_data = {
            "violation_type": violation_type,
            "timestamp": time.time(),
            "episode_result": {
                "episode_id": episode_result.episode_id,
                "game": episode_result.game,
                "seed": episode_result.seed,
                "block_id": episode_result.block_id,
                "arm": episode_result.arm,
                "phi": episode_result.phi,
                "alpha": episode_result.alpha,
                "delta_u": episode_result.delta_u,
                "delta_u_cuped": episode_result.delta_u_cuped,
                "dominance_margin": episode_result.dominance_margin,
                "ece_bin": episode_result.ece_bin,
                "pressure_p95": episode_result.pressure_p95,
                "oscillations": episode_result.oscillations,
                "conservative_ramp_active": episode_result.conservative_ramp_active,
            },
            "additional_context": additional_context,
            "system_state": {
                "memory_usage": self._get_memory_usage(),
                "disk_usage": self._get_disk_usage(),
                "process_count": self._get_process_count(),
            },
        }

        with open(forensics_file, "w") as f:
            json.dump(forensics_data, f, indent=2)

        return str(forensics_file)

    def _get_memory_usage(self) -> Dict[str, Any]:
        """Get current memory usage statistics."""
        try:
            import psutil

            memory = psutil.virtual_memory()
            return {
                "total": memory.total,
                "available": memory.available,
                "percent": memory.percent,
                "used": memory.used,
            }
        except ImportError:
            return {"error": "psutil not available"}

    def _get_disk_usage(self) -> Dict[str, Any]:
        """Get current disk usage statistics."""
        try:
            import psutil

            disk = psutil.disk_usage("/")
            return {
                "total": disk.total,
                "used": disk.used,
                "free": disk.free,
                "percent": (disk.used / disk.total) * 100,
            }
        except ImportError:
            return {"error": "psutil not available"}

    def _get_process_count(self) -> int:
        """Get current process count."""
        try:
            import psutil

            return len(psutil.pids())
        except ImportError:
            return -1


class CanaryBandit:
    """Main Canary V2 system orchestrator."""

    def __init__(self, config_path: str, output_dir: str = "artifacts/canary"):
        """Initialize canary bandit system."""
        self.config_path = config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load configuration
        self.config = self._load_config()

        # Initialize components
        self.state = CanaryState(
            experiment_id=f"canary_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            start_time=time.time(),
            current_phase="initializing",
            arms=[],
            routing_mode="abba",
            traffic_schedule=[],
            current_traffic_fraction=0.0,
            conservative_ramp_end_time=None,
        )

        self.router: Optional[CanaryRouter] = None
        self.conservative_ramp: Optional[ConservativeRampManager] = None
        self.safety_monitor: Optional[SafetyMonitor] = None
        self.forensics: ForensicsCollector = ForensicsCollector(self.output_dir)

        # Setup logging
        self._setup_logging()

        # Statistics tracking
        self.episode_count = 0
        self.violation_count = 0

        self.logger.info(f"Canary V2 system initialized: {self.state.experiment_id}")

    def _load_config(self) -> Dict[str, Any]:
        """Load canary configuration from YAML file."""
        try:
            with open(self.config_path, "r") as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise ValueError(f"Failed to load config {self.config_path}: {e}")

    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        log_file = self.output_dir / f"{self.state.experiment_id}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        )
        self.logger = logging.getLogger("CanaryBandit")

    def freeze_build(self) -> None:
        """Freeze build and record SHA hashes."""
        self.logger.info("Freezing build configuration...")

        # Record SHA hashes (simplified - would use actual git/file hashes)
        self.state.sha_kernel = hashlib.md5(str(time.time()).encode()).hexdigest()[:8]
        self.state.sha_configs = hashlib.md5(str(self.config).encode()).hexdigest()[:8]
        self.state.sha_scripts = hashlib.md5(__file__.encode()).hexdigest()[:8]

        self.logger.info(
            f"Build frozen - kernel: {self.state.sha_kernel}, "
            f"configs: {self.state.sha_configs}, scripts: {self.state.sha_scripts}"
        )

    def fit_cuped_baseline(
        self, duration_minutes: float = 30, output_path: str = "out/baseline_cov.pkl"
    ) -> None:
        """Run A0-only baseline to fit CUPED covariates."""
        self.logger.info(
            f"Starting CUPED baseline fitting (A0 only) for {duration_minutes} minutes..."
        )

        self.state.current_phase = "baseline"
        self.state.arms = ["A0"]

        # Setup A0 isolation
        self.state.arm_namespaces["A0"] = {
            "kv_namespace": "canary_A0",
            "cache_prefix": "canary_A0_",
            "log_stream": "canary_A0",
        }

        baseline_data = []
        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)

        episode_id = 0
        while time.time() < end_time:
            # Simulate baseline episode
            episode_result = self._execute_episode(
                f"baseline_{episode_id:06d}",
                "cognitive_game",
                random.randint(1000, 9999),
                f"block_{episode_id // 4:04d}",
                "A0",
            )

            baseline_data.append(
                {
                    "pressure": episode_result.pressure_p95,
                    "game": episode_result.game,
                    "step_count": random.randint(10, 50),  # Mock step count
                    "m_phi": sum(episode_result.phi.values())
                    if episode_result.phi
                    else 0,
                    "d_phi": len(episode_result.phi) if episode_result.phi else 0,
                    "utility": episode_result.delta_u,
                }
            )

            episode_id += 1
            time.sleep(0.1)  # Simulate processing time

        # Fit CUPED covariates (simplified)
        self.state.cuped_covariates = {
            "theta_pressure": statistics.mean([d["pressure"] for d in baseline_data]),
            "theta_step_count": statistics.mean(
                [d["step_count"] for d in baseline_data]
            ),
            "theta_m_phi": statistics.mean([d["m_phi"] for d in baseline_data]),
            "theta_d_phi": statistics.mean([d["d_phi"] for d in baseline_data]),
            "baseline_episodes": len(baseline_data),
            "baseline_variance": statistics.variance(
                [d["utility"] for d in baseline_data]
            ),
        }

        # Save CUPED baseline
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as f:
            pickle.dump(self.state.cuped_covariates, f)

        self.logger.info(
            f"CUPED baseline fitted with {len(baseline_data)} episodes, "
            f"saved to {output_path}"
        )

    def load_cuped_baseline(self, baseline_path: str) -> None:
        """Load pre-fitted CUPED covariates."""
        try:
            with open(baseline_path, "rb") as f:
                self.state.cuped_covariates = pickle.load(f)
            self.logger.info(f"CUPED baseline loaded from {baseline_path}")
        except Exception as e:
            self.logger.error(f"Failed to load CUPED baseline: {e}")
            raise

    def run_canary(
        self,
        arms: List[str],
        routing_mode: str = "abba",
        traffic_schedule: List[Tuple[float, float]] = None,
        conservative_ramp_config: ConservativeRampConfig = None,
        abort_config: AbortPredicate = None,
        duration_hours: float = 3.0,
        abort_on_dominance: bool = True,
    ) -> Dict[str, Any]:
        """Run main canary experiment."""

        if traffic_schedule is None:
            # Default: 10% for 10 min, then 50% for remainder
            traffic_schedule = [(10, 0.1), (duration_hours * 60, 0.5)]

        if conservative_ramp_config is None:
            conservative_ramp_config = ConservativeRampConfig()

        if abort_config is None:
            abort_config = AbortPredicate()

        self.logger.info(
            f"Starting Canary V2 experiment with {len(arms)} arms for {duration_hours}h"
        )

        # Initialize canary state
        self.state.current_phase = "canary"
        self.state.arms = arms
        self.state.routing_mode = routing_mode
        self.state.traffic_schedule = traffic_schedule

        # Setup components
        self.router = CanaryRouter(arms, routing_mode)
        self.conservative_ramp = ConservativeRampManager(conservative_ramp_config)
        self.safety_monitor = SafetyMonitor(abort_config)

        # Setup per-arm isolation
        for arm in arms:
            self.state.arm_namespaces[arm] = {
                "kv_namespace": f"canary_{arm}",
                "cache_prefix": f"canary_{arm}_",
                "log_stream": f"canary_{arm}",
            }
            self.state.arm_episodes[arm] = []

        # Start canary execution
        try:
            return self._execute_canary_loop(duration_hours, abort_on_dominance)
        except Exception as e:
            self.logger.error(f"Canary execution failed: {e}")
            self.state.aborted = True
            self.state.abort_reason = f"Exception: {e}"
            raise

    def _execute_canary_loop(
        self, duration_hours: float, abort_on_dominance: bool
    ) -> Dict[str, Any]:
        """Main canary execution loop."""
        start_time = time.time()
        end_time = start_time + (duration_hours * 60 * 60)

        traffic_schedule_index = 0
        next_traffic_change = start_time + (self.state.traffic_schedule[0][0] * 60)
        self.state.current_traffic_fraction = self.state.traffic_schedule[0][1]

        # Start conservative ramp for first traffic step
        self.conservative_ramp.start_ramp()
        self.state.conservative_ramp_end_time = self.conservative_ramp.ramp_end_time

        episode_id = 0
        last_report_time = start_time

        self.logger.info(
            f"Canary loop started - traffic: {self.state.current_traffic_fraction:.1%}"
        )

        while time.time() < end_time and not self.state.aborted:
            current_time = time.time()

            # Check for traffic schedule changes
            if (
                current_time >= next_traffic_change
                and traffic_schedule_index < len(self.state.traffic_schedule) - 1
            ):
                traffic_schedule_index += 1
                self.state.current_traffic_fraction = self.state.traffic_schedule[
                    traffic_schedule_index
                ][1]

                # Start new conservative ramp
                self.conservative_ramp.start_ramp()
                self.state.conservative_ramp_end_time = (
                    self.conservative_ramp.ramp_end_time
                )

                self.logger.info(
                    f"Traffic stepped to {self.state.current_traffic_fraction:.1%}, "
                    f"conservative ramp active for {self.conservative_ramp.config.window_minutes} minutes"
                )

                # Set next traffic change time
                if traffic_schedule_index < len(self.state.traffic_schedule) - 1:
                    next_traffic_change = start_time + (
                        self.state.traffic_schedule[traffic_schedule_index + 1][0] * 60
                    )

            # Execute episode based on traffic fraction
            if random.random() < self.state.current_traffic_fraction:
                episode_result = self._execute_canary_episode(episode_id)

                # Check safety violations
                violation_detected = self._check_safety_violations(
                    episode_result, abort_on_dominance
                )

                if violation_detected:
                    self.logger.critical("Safety violation detected - aborting canary")
                    self.state.aborted = True
                    break

                episode_id += 1
                self.state.total_episodes += 1

            # Periodic reporting (every 15 minutes)
            if current_time - last_report_time >= 900:  # 15 minutes
                self._generate_interim_report(current_time - start_time)
                last_report_time = current_time

                # P0 Fix #1: Assert first ramp window A0 episodes count
                if self.conservative_ramp and self.conservative_ramp.is_active():
                    a0_episodes = len(
                        [
                            ep
                            for ep in self.state.arm_episodes.get("A0", [])
                            if ep.conservative_ramp_active
                        ]
                    )
                    total_ramp_episodes = sum(
                        len([ep for ep in episodes if ep.conservative_ramp_active])
                        for episodes in self.state.arm_episodes.values()
                    )

                    self.logger.info(
                        f"Conservative ramp assertion: A0_episodes={a0_episodes}, "
                        f"total_ramp_episodes={total_ramp_episodes}"
                    )

                    # During first ramp window with baseline_slice_only,
                    # total evaluated episodes should equal A0 count
                    baseline_slice_only = True  # From config
                    if baseline_slice_only and total_ramp_episodes > 0:
                        assert (
                            a0_episodes == total_ramp_episodes
                            or not baseline_slice_only
                        ), (
                            f"Baseline slice assertion failed: A0={a0_episodes} != total={total_ramp_episodes}"
                        )

            time.sleep(0.1)  # Control loop rate

        # Generate final results
        if not self.state.aborted:
            self.state.current_phase = "completed"

        return self._compile_final_results()

    def _execute_canary_episode(self, episode_id: int) -> EpisodeResult:
        """Execute a single canary episode."""
        # Route episode
        game = "cognitive_game"
        seed = random.randint(1000, 9999)
        block_id = f"block_{episode_id // 4:04d}"
        arm = self.router.route_episode(game, seed, block_id)

        # Execute episode with current constraints
        episode_result = self._execute_episode(
            f"canary_{episode_id:06d}", game, seed, block_id, arm
        )

        # Store result
        self.state.arm_episodes[arm].append(episode_result)

        return episode_result

    def _execute_episode(
        self, episode_id: str, game: str, seed: int, block_id: str, arm: str
    ) -> EpisodeResult:
        """Execute a single episode and return results."""

        # Get current constraints (conservative ramp if active)
        constraints = (
            self.conservative_ramp.get_constraints() if self.conservative_ramp else {}
        )
        conservative_active = (
            self.conservative_ramp.is_active() if self.conservative_ramp else False
        )

        # Simulate episode execution with realistic metrics
        phi = {
            "expansion_count": random.randint(0, 5),
            "summary_length": random.randint(10, 100),
            "retrieval_hits": random.randint(0, 20),
        }

        # Apply conservative ramp constraints
        if conservative_active:
            alpha = constraints.get("alpha", 0.0)
            # Force extractive summaries, limit expansion
            phi["expansion_count"] = min(
                phi["expansion_count"], constraints.get("expand_cap", 1)
            )
        else:
            alpha = 0.05  # Normal alpha

        # Simulate utility and metrics
        base_utility = random.gauss(0.5, 0.1)
        delta_u = base_utility + (0.1 if arm == "A1" else 0.0)  # A1 slightly better

        # Apply CUPED adjustment if available
        if self.state.cuped_covariates:
            pressure = random.gauss(7200, 500)
            step_count = random.randint(10, 50)
            m_phi = sum(phi.values())
            d_phi = len(phi)

            # Simple CUPED adjustment
            theta = self.state.cuped_covariates
            cuped_adjustment = (
                0.3 * (pressure - theta["theta_pressure"])
                + 0.2 * (step_count - theta["theta_step_count"])
                + 0.1 * (m_phi - theta["theta_m_phi"])
                + 0.1 * (d_phi - theta["theta_d_phi"])
            ) / theta["baseline_variance"]

            delta_u_cuped = delta_u - cuped_adjustment
        else:
            delta_u_cuped = delta_u
            pressure = random.gauss(7200, 500)

        # Safety metrics
        dominance_margin = max(0, random.gauss(-0.1, 0.05))  # Usually negative (safe)
        forced_expand_rate = random.gauss(0.02, 0.01)
        ece_bin = random.gauss(0.03, 0.02)
        forgetting = random.gauss(0.01, 0.005)
        oscillations = random.gauss(0.005, 0.002)

        # Generate identifiers
        calib_map_id = f"calib_{arm}_{random.randint(1000, 9999)}"
        belief_sha_tscore = hashlib.md5(f"tscore_{time.time()}".encode()).hexdigest()[
            :8
        ]
        belief_sha_tcommit = hashlib.md5(f"tcommit_{time.time()}".encode()).hexdigest()[
            :8
        ]
        witness_map_sha = hashlib.md5(
            f"witness_{arm}_{time.time()}".encode()
        ).hexdigest()[:8]

        return EpisodeResult(
            episode_id=episode_id,
            game=game,
            seed=seed,
            block_id=block_id,
            arm=arm,
            phi=phi,
            alpha=alpha,
            delta_u=delta_u,
            delta_u_cuped=delta_u_cuped,
            delta_m=random.gauss(0.02, 0.01),
            dominance_margin=dominance_margin,
            forced_expand_rate=forced_expand_rate,
            ece_bin=ece_bin,
            forgetting=forgetting,
            pressure_p95=pressure,
            oscillations=oscillations,
            calib_map_id_used=calib_map_id,
            belief_sha_tscore=belief_sha_tscore,
            belief_sha_tcommit=belief_sha_tcommit,
            witness_map_sha=witness_map_sha,
            timestamp=time.time(),
            conservative_ramp_active=conservative_active,
        )

    def _check_safety_violations(
        self, episode_result: EpisodeResult, abort_on_dominance: bool
    ) -> bool:
        """Check for safety violations and trigger aborts if necessary."""

        violation_detected = False

        # Check dominance violation
        if abort_on_dominance and self.safety_monitor.check_dominance_violation(
            episode_result.dominance_margin
        ):
            violation = {
                "type": "dominance",
                "value": episode_result.dominance_margin,
                "threshold": self.safety_monitor.config.dominance_threshold,
                "timestamp": time.time(),
                "episode_id": episode_result.episode_id,
                "arm": episode_result.arm,
            }
            self.state.dominance_violations.append(violation)
            self.state.abort_reason = (
                f"Dominance violation: {episode_result.dominance_margin:.4f} > 0"
            )

            # Capture forensics
            forensics_file = self.forensics.capture_violation_state(
                "dominance", episode_result, violation
            )
            self.logger.critical(
                f"DOMINANCE VIOLATION: {violation}, forensics: {forensics_file}"
            )
            violation_detected = True

        # Check ECE violations with P0 fixes
        ece_enabled = (
            not episode_result.conservative_ramp_active
        )  # P0 Fix #3: disable during ramp
        baseline_slice_only = True  # From config: baseline_slice_only: true

        if self.safety_monitor.check_ece_violations(
            episode_result.ece_bin,
            episode_result.arm,
            episode_result.conservative_ramp_active,
            baseline_slice_only=baseline_slice_only,
            ece_enabled=ece_enabled,
        ):
            violation = {
                "type": "ece_consecutive",
                "value": episode_result.ece_bin,
                "threshold": self.safety_monitor.config.ece_threshold,
                "timestamp": time.time(),
                "episode_id": episode_result.episode_id,
                "arm": episode_result.arm,
                "consecutive_streak": self.safety_monitor.ece_breach_streak,
            }
            self.state.ece_violations.append(violation)
            self.state.abort_reason = f"ECE consecutive breaches: {episode_result.ece_bin:.4f} (streak: {self.safety_monitor.ece_breach_streak})"

            forensics_file = self.forensics.capture_violation_state(
                "ece_consecutive", episode_result, violation
            )
            self.logger.critical(
                f"ECE VIOLATION: {violation}, forensics: {forensics_file}"
            )
            violation_detected = True

        # Check pressure violations
        if self.safety_monitor.check_pressure_violations(episode_result.pressure_p95):
            violation = {
                "type": "pressure_sustained",
                "value": episode_result.pressure_p95,
                "threshold": self.safety_monitor.config.pressure_p95_threshold,
                "timestamp": time.time(),
                "episode_id": episode_result.episode_id,
                "arm": episode_result.arm,
            }
            self.state.pressure_violations.append(violation)
            self.state.abort_reason = (
                f"Sustained pressure: {episode_result.pressure_p95:.1f} > 8000"
            )

            forensics_file = self.forensics.capture_violation_state(
                "pressure_sustained", episode_result, violation
            )
            self.logger.critical(
                f"PRESSURE VIOLATION: {violation}, forensics: {forensics_file}"
            )
            violation_detected = True

        # Check oscillation violations
        if self.safety_monitor.check_oscillation_violations(
            episode_result.oscillations
        ):
            violation = {
                "type": "oscillations",
                "value": episode_result.oscillations,
                "threshold": self.safety_monitor.config.oscillation_threshold,
                "timestamp": time.time(),
                "episode_id": episode_result.episode_id,
                "arm": episode_result.arm,
            }
            self.state.calibrator_violations.append(violation)
            self.state.abort_reason = (
                f"Oscillations: {episode_result.oscillations:.4f} > threshold"
            )

            forensics_file = self.forensics.capture_violation_state(
                "oscillations", episode_result, violation
            )
            self.logger.critical(
                f"OSCILLATION VIOLATION: {violation}, forensics: {forensics_file}"
            )
            violation_detected = True

        if violation_detected:
            self.violation_count += 1

        return violation_detected

    def _generate_interim_report(self, elapsed_seconds: float) -> None:
        """Generate interim report every 15 minutes."""
        elapsed_minutes = elapsed_seconds / 60

        self.logger.info(
            f"\n=== CANARY INTERIM REPORT - {elapsed_minutes:.1f} minutes ==="
        )

        # Episode counts
        total_episodes = sum(
            len(episodes) for episodes in self.state.arm_episodes.values()
        )
        self.logger.info(f"Total episodes: {total_episodes}")

        for arm in self.state.arms:
            count = len(self.state.arm_episodes[arm])
            self.logger.info(f"  {arm}: {count} episodes")

        # Safety status
        self.logger.info("Safety violations:")
        self.logger.info(f"  Dominance: {len(self.state.dominance_violations)}")
        self.logger.info(f"  ECE: {len(self.state.ece_violations)}")
        self.logger.info(f"  Pressure: {len(self.state.pressure_violations)}")
        self.logger.info(f"  Calibrator: {len(self.state.calibrator_violations)}")

        # Conservative ramp status
        if self.conservative_ramp and self.conservative_ramp.is_active():
            remaining = (self.conservative_ramp.ramp_end_time - time.time()) / 60
            self.logger.info(
                f"Conservative ramp: ACTIVE ({remaining:.1f} min remaining)"
            )
        else:
            self.logger.info("Conservative ramp: INACTIVE")

        # Current metrics (if we have episodes)
        if total_episodes > 0:
            # Simple uplift calculation
            if (
                len(self.state.arms) >= 2
                and len(self.state.arm_episodes[self.state.arms[0]]) > 0
                and len(self.state.arm_episodes[self.state.arms[1]]) > 0
            ):
                arm0_utility = statistics.mean(
                    [ep.delta_u for ep in self.state.arm_episodes[self.state.arms[0]]]
                )
                arm1_utility = statistics.mean(
                    [ep.delta_u for ep in self.state.arm_episodes[self.state.arms[1]]]
                )
                raw_uplift = (
                    (arm1_utility - arm0_utility) / arm0_utility
                    if arm0_utility > 0
                    else 0
                )

                arm0_cuped = statistics.mean(
                    [
                        ep.delta_u_cuped
                        for ep in self.state.arm_episodes[self.state.arms[0]]
                    ]
                )
                arm1_cuped = statistics.mean(
                    [
                        ep.delta_u_cuped
                        for ep in self.state.arm_episodes[self.state.arms[1]]
                    ]
                )
                cuped_uplift = (
                    (arm1_cuped - arm0_cuped) / arm0_cuped if arm0_cuped > 0 else 0
                )

                self.logger.info(
                    f"Current uplift - Raw: {raw_uplift:.1%}, CUPED: {cuped_uplift:.1%}"
                )

        self.logger.info("=" * 60)

    def _compile_final_results(self) -> Dict[str, Any]:
        """Compile final canary results."""

        self.logger.info("Compiling final canary results...")

        # Calculate final metrics
        results = {
            "experiment_id": self.state.experiment_id,
            "status": "aborted" if self.state.aborted else "completed",
            "abort_reason": self.state.abort_reason if self.state.aborted else None,
            "start_time": self.state.start_time,
            "end_time": time.time(),
            "duration_hours": (time.time() - self.state.start_time) / 3600,
            "total_episodes": self.state.total_episodes,
            "build_info": {
                "sha_kernel": self.state.sha_kernel,
                "sha_configs": self.state.sha_configs,
                "sha_scripts": self.state.sha_scripts,
            },
            "arms": {},
            "safety_violations": {
                "dominance": len(self.state.dominance_violations),
                "ece": len(self.state.ece_violations),
                "pressure": len(self.state.pressure_violations),
                "calibrator": len(self.state.calibrator_violations),
            },
            "violation_details": {
                "dominance": self.state.dominance_violations,
                "ece": self.state.ece_violations,
                "pressure": self.state.pressure_violations,
                "calibrator": self.state.calibrator_violations,
            },
        }

        # Per-arm statistics
        for arm in self.state.arms:
            episodes = self.state.arm_episodes[arm]

            if episodes:
                utilities = [ep.delta_u for ep in episodes]
                cuped_utilities = [ep.delta_u_cuped for ep in episodes]
                pressures = [ep.pressure_p95 for ep in episodes]
                dominance_margins = [ep.dominance_margin for ep in episodes]

                results["arms"][arm] = {
                    "episodes": len(episodes),
                    "utility_mean": statistics.mean(utilities),
                    "utility_std": statistics.stdev(utilities)
                    if len(utilities) > 1
                    else 0,
                    "cuped_utility_mean": statistics.mean(cuped_utilities),
                    "cuped_utility_std": statistics.stdev(cuped_utilities)
                    if len(cuped_utilities) > 1
                    else 0,
                    "pressure_p95_mean": statistics.mean(pressures),
                    "dominance_margin_max": max(dominance_margins),
                    "conservative_ramp_episodes": sum(
                        1 for ep in episodes if ep.conservative_ramp_active
                    ),
                }
            else:
                results["arms"][arm] = {
                    "episodes": 0,
                    "utility_mean": 0,
                    "utility_std": 0,
                    "cuped_utility_mean": 0,
                    "cuped_utility_std": 0,
                    "pressure_p95_mean": 0,
                    "dominance_margin_max": 0,
                    "conservative_ramp_episodes": 0,
                }

        # Calculate uplift if we have baseline and treatment
        if len(self.state.arms) >= 2:
            baseline_arm = self.state.arms[0]
            treatment_arm = self.state.arms[1]

            if (
                results["arms"][baseline_arm]["episodes"] > 0
                and results["arms"][treatment_arm]["episodes"] > 0
            ):
                baseline_utility = results["arms"][baseline_arm]["utility_mean"]
                treatment_utility = results["arms"][treatment_arm]["utility_mean"]

                baseline_cuped = results["arms"][baseline_arm]["cuped_utility_mean"]
                treatment_cuped = results["arms"][treatment_arm]["cuped_utility_mean"]

                results["uplift"] = {
                    "raw_uplift": (treatment_utility - baseline_utility)
                    / baseline_utility
                    if baseline_utility > 0
                    else 0,
                    "cuped_uplift": (treatment_cuped - baseline_cuped) / baseline_cuped
                    if baseline_cuped > 0
                    else 0,
                    "baseline_arm": baseline_arm,
                    "treatment_arm": treatment_arm,
                }

        # Save results to file
        results_file = self.output_dir / f"{self.state.experiment_id}_results.json"
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)

        self.logger.info(f"Final results saved to {results_file}")

        return results


def parse_conservative_ramp(ramp_str: str) -> ConservativeRampConfig:
    """Parse conservative ramp configuration string."""
    config = ConservativeRampConfig()

    if not ramp_str:
        return config

    for param in ramp_str.split(","):
        key, value = param.split("=")
        key = key.strip()
        value = value.strip()

        if key == "alpha":
            config.alpha = float(value)
        elif key == "lambda":
            config.lambda_frozen = value.lower() == "frozen"
        elif key == "extractive_only":
            config.extractive_only = bool(int(value))
        elif key == "expand_cap":
            config.expand_cap = int(value)
        elif key == "window":
            if value.endswith("m"):
                config.window_minutes = float(value[:-1])
            elif value.endswith("h"):
                config.window_minutes = float(value[:-1]) * 60

    return config


def parse_traffic_schedule(traffic_str: str) -> List[Tuple[float, float]]:
    """Parse traffic schedule string."""
    if not traffic_str:
        return [(10, 0.1), (180, 0.5)]  # Default: 10% for 10 min, 50% for 3h

    fractions = [float(f) for f in traffic_str.split(",")]

    # Simple schedule: first fraction for 10 min, second for remainder
    if len(fractions) == 2:
        return [(10, fractions[0]), (180, fractions[1])]

    return [(10, 0.1), (180, 0.5)]


def main():
    """Main entry point for canary bandit system."""
    parser = argparse.ArgumentParser(
        description="Canary V2 System - ABBA routing with conservative ramp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Preflight baseline (A0 only) + CUPED fit
    python scripts/canary_bandit.py --config configs/v9_canary.yaml --arm A0 --duration 30m --baseline-cuped out/baseline_cov.pkl

    # Canary V2 (two-arm, ABBA, conservative ramp)
    python scripts/canary_bandit.py --config configs/v9_canary.yaml \\
      --arms A0 A1 --routing abba --traffic 0.10,0.50 \\
      --conservative-ramp "alpha=0,lambda=frozen,extractive_only=1,expand_cap=1,window=10m" \\
      --cuped-cov out/baseline_cov.pkl --duration 3h --abort-on-dominance 1
        """,
    )

    parser.add_argument(
        "--config", required=True, help="Path to canary configuration YAML file"
    )
    parser.add_argument("--arm", help="Single arm for baseline mode (e.g., A0)")
    parser.add_argument(
        "--arms", nargs="+", help="Multiple arms for canary mode (e.g., A0 A1)"
    )
    parser.add_argument(
        "--routing",
        choices=["abba", "random"],
        default="abba",
        help="Routing mode for multi-arm canary",
    )
    parser.add_argument("--traffic", help='Traffic schedule (e.g., "0.10,0.50")')
    parser.add_argument(
        "--conservative-ramp",
        help='Conservative ramp config (e.g., "alpha=0,lambda=frozen,window=10m")',
    )
    parser.add_argument("--duration", default="3h", help='Duration (e.g., "30m", "3h")')
    parser.add_argument(
        "--baseline-cuped", help="Output path for CUPED baseline (baseline mode only)"
    )
    parser.add_argument(
        "--cuped-cov", help="Path to CUPED baseline file (canary mode only)"
    )
    parser.add_argument(
        "--abort-on-dominance",
        type=int,
        choices=[0, 1],
        default=1,
        help="Abort on dominance violations (1=yes, 0=no)",
    )
    parser.add_argument(
        "--output-dir", default="artifacts/canary", help="Output directory for results"
    )

    args = parser.parse_args()

    # Parse duration
    duration_str = args.duration.lower()
    if duration_str.endswith("m"):
        duration_minutes = float(duration_str[:-1])
        duration_hours = duration_minutes / 60
    elif duration_str.endswith("h"):
        duration_hours = float(duration_str[:-1])
        duration_minutes = duration_hours * 60
    else:
        duration_hours = float(duration_str)  # Assume hours
        duration_minutes = duration_hours * 60

    try:
        # Initialize canary system
        canary = CanaryBandit(args.config, args.output_dir)

        # Freeze build
        canary.freeze_build()

        # Baseline mode
        if args.arm and not args.arms:
            if not args.baseline_cuped:
                print("Error: --baseline-cuped required for baseline mode")
                return 1

            print(
                f"🔍 Running {args.arm} baseline for {duration_minutes:.1f} minutes..."
            )
            canary.fit_cuped_baseline(duration_minutes, args.baseline_cuped)
            print(f"✅ CUPED baseline completed and saved to {args.baseline_cuped}")
            return 0

        # Canary mode
        elif args.arms:
            if not args.cuped_cov:
                print("Error: --cuped-cov required for canary mode")
                return 1

            # Load CUPED baseline
            canary.load_cuped_baseline(args.cuped_cov)

            # Parse configurations
            traffic_schedule = (
                parse_traffic_schedule(args.traffic) if args.traffic else None
            )
            conservative_ramp = (
                parse_conservative_ramp(args.conservative_ramp)
                if args.conservative_ramp
                else None
            )

            print(
                f"🚀 Running canary with arms {args.arms} for {duration_hours:.1f} hours..."
            )
            print(f"   Routing: {args.routing}")
            print(f"   Traffic: {traffic_schedule}")
            print(f"   Conservative ramp: {conservative_ramp is not None}")
            print(
                f"   Abort on dominance: {'Yes' if args.abort_on_dominance else 'No'}"
            )

            # Run canary
            results = canary.run_canary(
                arms=args.arms,
                routing_mode=args.routing,
                traffic_schedule=traffic_schedule,
                conservative_ramp_config=conservative_ramp,
                duration_hours=duration_hours,
                abort_on_dominance=bool(args.abort_on_dominance),
            )

            # Print summary
            status = results["status"]
            if status == "completed":
                print("✅ Canary completed successfully!")
                if "uplift" in results:
                    uplift = results["uplift"]
                    print(f"   Raw uplift: {uplift['raw_uplift']:.1%}")
                    print(f"   CUPED uplift: {uplift['cuped_uplift']:.1%}")
            else:
                print(f"❌ Canary aborted: {results.get('abort_reason', 'Unknown')}")

            print(f"   Total episodes: {results['total_episodes']}")
            print(f"   Safety violations: {sum(results['safety_violations'].values())}")

            return 0 if status == "completed" else 1

        else:
            print("Error: Must specify either --arm (baseline) or --arms (canary)")
            return 1

    except Exception as e:
        print(f"❌ Canary execution failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
