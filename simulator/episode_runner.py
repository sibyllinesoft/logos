"""
Enhanced Episode Runner with Progress Watchdogs
Constrained S-Expression Agent System

Implements episode execution with progress monitoring, no_progress detection,
and comprehensive logging as specified in PR-A requirements.
"""

import logging
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass
from enum import Enum

from simulator.toyworld import ToyWorld
from simulator.action_selector import RiskBasedActionSelector
from simulator.risk import calculate_risk
from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith

logger = logging.getLogger(__name__)


class EpisodeTerminationReason(Enum):
    """Possible reasons for episode termination."""

    SUCCESS = "success"
    TIMEOUT = "timeout"
    NO_PROGRESS = "no_progress"
    ERROR = "error"


@dataclass
class EpisodeResult:
    """Results from a complete episode."""

    success: bool
    termination_reason: EpisodeTerminationReason
    steps_taken: int
    total_risk_reduction: float
    final_risk: float
    initial_risk: float
    avg_delta_risk_per_step: float
    risk_history: List[float]
    action_history: List[Dict[str, Any]]
    episode_duration_seconds: float
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging/serialization."""
        return {
            "success": self.success,
            "termination_reason": self.termination_reason.value,
            "steps_taken": self.steps_taken,
            "total_risk_reduction": self.total_risk_reduction,
            "final_risk": self.final_risk,
            "initial_risk": self.initial_risk,
            "avg_delta_risk_per_step": self.avg_delta_risk_per_step,
            "episode_duration_seconds": self.episode_duration_seconds,
            "error_message": self.error_message,
        }


class EpisodeRunner:
    """
    Enhanced episode runner with progress monitoring and risk-based action selection.

    Implements PR-A requirements:
    1. Progress watchdogs to avoid infinite flail
    2. Risk-based action selection
    3. Comprehensive logging with ΔRisk per step
    4. Proper termination with error codes
    """

    def __init__(
        self,
        domain: str = "combined",
        max_steps: int = 200,
        enable_progress_watchdog: bool = True,
        enable_risk_based_selection: bool = True,
        enable_comprehensive_logging: bool = True,
    ):
        self.domain = domain
        self.max_steps = max_steps
        self.enable_progress_watchdog = enable_progress_watchdog
        self.enable_risk_based_selection = enable_risk_based_selection
        self.enable_comprehensive_logging = enable_comprehensive_logging

        logger.info(
            f"EpisodeRunner initialized: domain={domain}, max_steps={max_steps}"
        )

    def run_episode(
        self, world: ToyWorld, action_generator: Optional[callable] = None
    ) -> EpisodeResult:
        """
        Run a complete episode with progress monitoring.

        Args:
            world: Initialized ToyWorld instance
            action_generator: Optional custom action generator, defaults to risk-based

        Returns:
            EpisodeResult with comprehensive metrics and termination reason
        """
        start_time = time.time()

        # Initialize action selector with progress watchdog
        if self.enable_risk_based_selection and action_generator is None:
            action_selector = RiskBasedActionSelector(
                domain=self.domain,
                enable_logging=self.enable_comprehensive_logging,
                enable_assertions=self.enable_progress_watchdog,
            )
            action_generator = self._create_risk_based_action_generator(
                action_selector, world
            )

        # Initialize tracking variables
        initial_risk = self._get_current_risk(world)
        risk_history = [initial_risk]
        action_history = []
        step_count = 0
        termination_reason = EpisodeTerminationReason.TIMEOUT
        error_message = None

        logger.info(f"🚀 Starting episode - Initial risk: {initial_risk:.6f}")

        try:
            for step in range(self.max_steps):
                # Check if episode is done
                if self._is_episode_done(world):
                    termination_reason = EpisodeTerminationReason.SUCCESS
                    logger.info(f"✅ Episode completed successfully in {step} steps!")
                    break

                # Get current risk
                current_risk = self._get_current_risk(world)

                # Generate action
                try:
                    action = action_generator()
                    if action is None:
                        logger.warning(
                            "Action generator returned None - no valid actions"
                        )
                        termination_reason = EpisodeTerminationReason.ERROR
                        error_message = "No valid actions available"
                        break

                except RuntimeError as e:
                    if "No progress detected" in str(e):
                        termination_reason = EpisodeTerminationReason.NO_PROGRESS
                        error_message = str(e)
                        logger.error(f"🛑 Episode terminated - {e}")
                        break
                    else:
                        raise  # Re-raise other RuntimeErrors

                # Execute action
                old_risk = current_risk
                new_state, cost, done, info = world.step(action)
                new_risk = info.get("risk", self._get_current_risk(world))
                delta_risk = old_risk - new_risk

                # Log step with comprehensive metrics
                if self.enable_comprehensive_logging:
                    self._log_step_metrics(
                        step, action, old_risk, new_risk, delta_risk, cost, info
                    )

                # Update tracking
                risk_history.append(new_risk)
                action_history.append(
                    {
                        "step": step,
                        "action": action,
                        "risk_before": old_risk,
                        "risk_after": new_risk,
                        "delta_risk": delta_risk,
                        "valid_action": info.get("valid_action", True),
                    }
                )

                step_count = step + 1

                # Check for early success
                if done or self._is_episode_done(world):
                    termination_reason = EpisodeTerminationReason.SUCCESS
                    logger.info(
                        f"✅ Episode completed successfully in {step_count} steps!"
                    )
                    break

        except Exception as e:
            termination_reason = EpisodeTerminationReason.ERROR
            error_message = str(e)
            logger.error(f"💥 Episode failed with error: {e}")

        # Calculate final metrics
        end_time = time.time()
        final_risk = self._get_current_risk(world)
        total_risk_reduction = initial_risk - final_risk
        avg_delta_risk = total_risk_reduction / max(step_count, 1)

        # Create result
        result = EpisodeResult(
            success=(termination_reason == EpisodeTerminationReason.SUCCESS),
            termination_reason=termination_reason,
            steps_taken=step_count,
            total_risk_reduction=total_risk_reduction,
            final_risk=final_risk,
            initial_risk=initial_risk,
            avg_delta_risk_per_step=avg_delta_risk,
            risk_history=risk_history,
            action_history=action_history,
            episode_duration_seconds=end_time - start_time,
            error_message=error_message,
        )

        # Log final summary
        self._log_episode_summary(result)

        return result

    def _create_risk_based_action_generator(
        self, action_selector: RiskBasedActionSelector, world: ToyWorld
    ) -> callable:
        """Create risk-based action generator function."""

        def generate_action() -> Optional[Dict[str, Any]]:
            # Get valid actions from world
            valid_actions = self._get_valid_actions(world)

            if not valid_actions:
                return None

            # Create simulator step function
            def simulator_step_fn(action):
                # Save current state
                old_state = world.state

                try:
                    # Execute action in world
                    new_state, cost, done, info = world.step(action)
                    return new_state, cost, done, info
                finally:
                    # Restore state (this is simulation)
                    world.state = old_state

            # Use action selector
            chosen_action, metrics = action_selector.select_action(
                world.state.to_dict()
                if hasattr(world.state, "to_dict")
                else world.state,
                valid_actions,
                simulator_step_fn,
                max_candidates=10,
            )

            return chosen_action

        return generate_action

    def _get_valid_actions(self, world: ToyWorld) -> List[Dict[str, Any]]:
        """Get list of valid actions for current world state."""
        actions = []

        # Add Hanoi actions
        num_towers = 3
        for from_tower in range(num_towers):
            for to_tower in range(num_towers):
                if from_tower != to_tower:
                    # Check if move is valid
                    if world.state.hanoi.is_valid_move(from_tower, to_tower):
                        actions.append(
                            {
                                "type": "hanoi_move",
                                "from_tower": from_tower,
                                "to_tower": to_tower,
                            }
                        )

        # Add arithmetic actions (if domain supports it)
        if hasattr(world.state, "arithmetic"):
            arithmetic_actions = [
                {
                    "type": "arithmetic_op",
                    "variable": "x",
                    "operation": "add",
                    "value": 0.1,
                },
                {
                    "type": "arithmetic_op",
                    "variable": "x",
                    "operation": "subtract",
                    "value": 0.1,
                },
                {
                    "type": "arithmetic_op",
                    "variable": "y",
                    "operation": "add",
                    "value": 0.1,
                },
                {
                    "type": "arithmetic_op",
                    "variable": "y",
                    "operation": "subtract",
                    "value": 0.1,
                },
                {
                    "type": "arithmetic_op",
                    "variable": "x",
                    "operation": "multiply",
                    "value": 1.1,
                },
                {
                    "type": "arithmetic_op",
                    "variable": "y",
                    "operation": "multiply",
                    "value": 1.1,
                },
            ]
            actions.extend(arithmetic_actions)

        return actions

    def _get_current_risk(self, world: ToyWorld) -> float:
        """Get current risk from world state."""
        if hasattr(world.state, "get_risk"):
            return world.state.get_risk()
        else:
            # Fallback to manual calculation
            if hasattr(world.state, "to_dict"):
                state_dict = world.state.to_dict()
            else:
                state_dict = world.state
            return calculate_risk(state_dict, self.domain)

    def _is_episode_done(self, world: ToyWorld) -> bool:
        """Check if episode is complete using proper terminal conditions."""
        try:
            # Check Hanoi completion
            hanoi_done = False
            if hasattr(world.state, "hanoi"):
                hanoi_dict = (
                    world.state.hanoi.to_dict()
                    if hasattr(world.state.hanoi, "to_dict")
                    else world.state.hanoi
                )
                hanoi_done = is_done_hanoi(hanoi_dict)

            # Check Blocks completion (if present)
            blocks_done = True  # Default to true if no blocks domain
            if hasattr(world.state, "blocks"):
                blocks_dict = (
                    world.state.blocks.to_dict()
                    if hasattr(world.state.blocks, "to_dict")
                    else world.state.blocks
                )
                blocks_done = is_done_blocks(blocks_dict)

            # Check Arithmetic completion (if present)
            arith_done = True  # Default to true if no arithmetic domain
            if hasattr(world.state, "arithmetic"):
                arith_dict = (
                    world.state.arithmetic.to_dict()
                    if hasattr(world.state.arithmetic, "to_dict")
                    else world.state.arithmetic
                )
                arith_done = is_done_arith(arith_dict)

            return hanoi_done and blocks_done and arith_done

        except Exception as e:
            logger.warning(f"Error checking episode completion: {e}")
            return False

    def _log_step_metrics(
        self,
        step: int,
        action: Dict[str, Any],
        risk_before: float,
        risk_after: float,
        delta_risk: float,
        cost: Any,
        info: Dict[str, Any],
    ):
        """Log comprehensive step metrics as required by PR-A."""
        cost_scalar = getattr(cost, "dt", 1.0) if hasattr(cost, "dt") else 1.0

        logger.info(
            f"Step {step}: {action} | "
            f"ΔRisk: {delta_risk:.6f} | "
            f"Risk: {risk_before:.6f} → {risk_after:.6f} | "
            f"Cost: {cost_scalar:.3f} | "
            f"Valid: {info.get('valid_action', True)}"
        )

        # Additional debug info if risk increased
        if delta_risk < 0:
            logger.warning(
                f"Risk increased by {abs(delta_risk):.6f} - suboptimal action"
            )

    def _log_episode_summary(self, result: EpisodeResult):
        """Log comprehensive episode summary."""
        logger.info("\n📊 Episode Summary:")
        logger.info(f"   Result: {'SUCCESS' if result.success else 'FAILED'}")
        logger.info(f"   Termination: {result.termination_reason.value}")
        logger.info(f"   Steps taken: {result.steps_taken}")
        logger.info(f"   Initial risk: {result.initial_risk:.6f}")
        logger.info(f"   Final risk: {result.final_risk:.6f}")
        logger.info(f"   Total risk reduction: {result.total_risk_reduction:.6f}")
        logger.info(f"   Average ΔRisk per step: {result.avg_delta_risk_per_step:.6f}")
        logger.info(f"   Episode duration: {result.episode_duration_seconds:.3f}s")

        if result.error_message:
            logger.info(f"   Error: {result.error_message}")

        # Risk trend analysis
        if len(result.risk_history) >= 3:
            recent_risks = result.risk_history[-3:]
            trend = recent_risks[0] - recent_risks[-1]
            logger.info(f"   Recent risk trend: {trend:.6f} (last 3 steps)")


def run_single_episode(
    domain: str = "combined",
    seed: int = 42,
    max_steps: int = 50,
    config: Optional[Dict[str, Any]] = None,
) -> EpisodeResult:
    """
    Convenience function to run a single episode.

    Args:
        domain: Domain name ('hanoi', 'blocks', 'arith', 'combined')
        seed: Random seed for reproducibility
        max_steps: Maximum steps before timeout
        config: Optional world configuration

    Returns:
        EpisodeResult with comprehensive metrics
    """
    # Initialize world
    world_config = config or {"num_disks": 3}
    world = ToyWorld(seed=seed, config=world_config)

    # Initialize runner
    runner = EpisodeRunner(
        domain=domain,
        max_steps=max_steps,
        enable_progress_watchdog=True,
        enable_risk_based_selection=True,
        enable_comprehensive_logging=True,
    )

    # Run episode
    return runner.run_episode(world)


if __name__ == "__main__":
    # Test the episode runner
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    print("🧪 Testing Enhanced Episode Runner...")

    # Test successful episode
    result = run_single_episode(domain="hanoi", seed=123, max_steps=20)

    print("\n✅ Episode Results:")
    print(f"   Success: {result.success}")
    print(f"   Reason: {result.termination_reason.value}")
    print(f"   Steps: {result.steps_taken}")
    print(f"   Risk reduction: {result.total_risk_reduction:.6f}")

    # Test stagnation detection
    print("\n🧪 Testing stagnation detection...")

    # Create a world that's hard to solve to test timeout/no_progress
    result2 = run_single_episode(domain="hanoi", seed=999, max_steps=5)
    print(f"   Limited steps result: {result2.termination_reason.value}")

    print("\n✅ Episode runner tests completed!")
