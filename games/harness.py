"""
Games-to-CRM Planner Integration Harness
Wires each game's environment step through the VOI-MCTS planner system

As per TODO.md A3: Route each game's environment step through the planner's
VOI-MCTS (Phase-3), not a direct greedy loop.
Enable CRM candidate actions in search when:
- token pressure ≥ 0.9·8k, or
- predicted VOI for a (ref ...) ≥ τ (from config)
"""

import logging
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass
from enum import Enum

from search.voi_mcts import VOIMCTSSearcher, SearchConfig
from lrm.planner.state import PlannerState, create_planner_state
from lrm.planner.transitions_crm import CRMTransitions
from lrm.voi.policies import create_policy_manager
from lrm.ir.types import *
from lrm.memory import LStore, LIndex
from games.golden_seeds import get_game_seed

# Import all supported games (fallback gracefully for missing games)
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

logger = logging.getLogger(__name__)


@dataclass
class GameAction(Action):
    """Game-specific action wrapper for VOI-MCTS integration"""

    game_type: str
    action_type: str
    params: Dict[str, Any] = None

    def __post_init__(self):
        if self.params is None:
            self.params = {}


class GameType(Enum):
    """Supported cognitive game types"""

    MASTERMIND = "mastermind"
    BATTLESHIP = "battleship"
    LOGIC_GRID = "logic_grid"
    EVENT_LOG = "event_log"
    GRIDWORLD = "gridworld"
    CRAFTING = "crafting"


@dataclass
class GamePlannerConfig:
    """Configuration for game-planner integration"""

    # CRM triggering conditions
    token_pressure_threshold: float = 0.9  # As per spec: ≥ 0.9·8k
    voi_threshold: float = 0.3  # τ from config
    context_limit_tokens: int = 8000  # As per spec

    # VOI-MCTS configuration
    max_simulations: int = 100
    time_limit: float = 10.0
    c_puct: float = 1.0
    beta: float = 0.3  # Entropy weight
    eta: float = 0.2  # Variance penalty

    # Candidate action depth
    crm_candidate_depth: int = 2  # depth-2 kept as per spec

    # Policy configuration
    expand_trigger: str = "voi_threshold"
    gc_cadence: str = "on_pressure"

    # Golden seeds
    seeds: List[int] = None

    def __post_init__(self):
        if self.seeds is None:
            self.seeds = [111, 222, 333]  # As per spec


class GamePlanner:
    """
    Integrates cognitive games with VOI-MCTS planner and CRM system.

    Key responsibilities:
    - Route game environment steps through VOI-MCTS
    - Enable CRM actions in search when conditions met
    - Maintain planner state and CRM policies
    """

    def __init__(self, config: GamePlannerConfig = None):
        self.config = config or GamePlannerConfig()

        # Initialize VOI-MCTS searcher
        search_config = SearchConfig(
            c_puct=self.config.c_puct,
            beta=self.config.beta,
            eta=self.config.eta,
            max_simulations=self.config.max_simulations,
            time_limit=self.config.time_limit,
            enable_blackwell=True,  # Keep dominance checks active
            enable_transposition=True,
            enable_budget_control=True,
        )
        self.searcher = VOIMCTSSearcher(search_config)

        # Initialize CRM components
        self.store = LStore()
        self.index = LIndex()
        self.planner_state = create_planner_state(
            store=self.store,
            index=self.index,
            max_tokens=self.config.context_limit_tokens,
        )

        # Initialize CRM transitions and policies
        self.crm_transitions = CRMTransitions()
        policy_config = {
            "expand_trigger": self.config.expand_trigger,
            "voi_threshold": self.config.voi_threshold,
            "gc_cadence": self.config.gc_cadence,
        }
        self.policy_manager = create_policy_manager(policy_config)

        # Game instances cache
        self._game_instances: Dict[GameType, Any] = {}

        logger.info(f"GamePlanner initialized with config: {self.config}")

    def next_action(
        self, state: Any, candidates: str = "world+crm"
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Core integration point: planner.next_action(state, candidates='world+crm')

        Routes game environment step through VOI-MCTS planner as per TODO.md A3.

        Args:
            state: Current game state
            candidates: Action candidate set ('world+crm' enables CRM actions)

        Returns:
            (selected_action, search_statistics)
        """
        logger.debug(
            f"next_action called with candidates='{candidates}' on state: {type(state).__name__}"
        )

        # Generate action candidates
        game_actions = self._generate_game_actions(state)
        crm_actions = []

        if candidates == "world+crm" and self._should_enable_crm(state):
            crm_actions = self._generate_crm_actions(state)
            logger.info(f"CRM enabled: {len(crm_actions)} CRM actions available")

        all_actions = game_actions + crm_actions

        if not all_actions:
            logger.warning("No actions available - returning pass action")
            return self._create_pass_action(), {"total_actions": 0}

        # Store current state for CRM action context
        self._current_state = state

        # Execute VOI-MCTS search
        try:
            root_node, search_stats = self.searcher.search(
                initial_state=state,
                action_generator=lambda s: self._get_actions_for_state(s, candidates),
                reward_function=self._compute_reward,
                transition_function=self._apply_action,
                terminal_check=self._is_terminal,
            )

            # Select best action
            best_action = self.searcher.get_best_action()

            if best_action is None:
                logger.warning("No best action found - using first available")
                best_action = all_actions[0]

            # Update planner state if CRM action was selected
            if self._is_crm_action(best_action):
                self._update_planner_state(best_action)

            # Combine search statistics
            stats = {
                **search_stats,
                "crm_actions_considered": len(crm_actions),
                "total_actions": len(all_actions),
                "token_pressure": self.planner_state.get_token_pressure(),
                "planner_timestep": self.planner_state.timestep,
            }

            return best_action, stats

        except Exception as e:
            logger.error(f"VOI-MCTS search failed: {e}")
            # Fallback to first action
            return all_actions[0], {"error": str(e), "fallback": True}

    def _should_enable_crm(self, state: Any) -> bool:
        """
        Check if CRM actions should be enabled based on spec conditions:
        - token pressure ≥ 0.9·8k, or
        - predicted VOI for a (ref ...) ≥ τ (from config)
        """
        # Check token pressure condition
        token_pressure = self.planner_state.get_token_pressure()
        if token_pressure >= self.config.token_pressure_threshold:
            logger.debug(f"CRM enabled due to token pressure: {token_pressure:.3f}")
            return True

        # Check VOI condition for refs
        refs = self.planner_state.get_refs_in_working_memory()
        for ref_path, ref_node in refs.items():
            voi_score = self._compute_ref_voi(ref_node, state)
            if voi_score >= self.config.voi_threshold:
                logger.debug(
                    f"CRM enabled due to high VOI ref: {ref_path} (VOI={voi_score:.3f})"
                )
                return True

        return False

    def _generate_game_actions(self, state: Any) -> List[Action]:
        """Generate game-specific actions for current state"""
        game_type = self._infer_game_type(state)

        if game_type == GameType.MASTERMIND:
            return self._generate_mastermind_actions(state)
        elif game_type == GameType.BATTLESHIP:
            return self._generate_battleship_actions(state)
        elif game_type == GameType.LOGIC_GRID:
            return self._generate_logicgrid_actions(state)
        elif game_type == GameType.EVENT_LOG:
            return self._generate_eventlog_actions(state)
        elif game_type == GameType.GRIDWORLD:
            return self._generate_gridworld_actions(state)
        elif game_type == GameType.CRAFTING:
            return self._generate_crafting_actions(state)
        else:
            logger.warning(f"Unknown game type for state: {type(state)}")
            return []

    def _generate_crm_actions(self, state: Any) -> List[Action]:
        """
        Generate CRM candidate actions as per spec:
        (collapse, expand, query, create-index, gc-mark, gc-sweep)
        """
        crm_actions = []

        # Generate collapse candidates
        collapse_candidates = self.policy_manager.get_collapse_candidates(
            self.planner_state
        )
        for path in collapse_candidates:
            action = CollapseAction(
                target=Path(path), summary_policy="extractive_pointers"
            )
            crm_actions.append(action)

        # Generate expand candidates
        voi_scores = self._compute_voi_scores()
        expand_candidates = self.policy_manager.get_expand_candidates(
            self.planner_state, voi_scores
        )
        for ref_id in expand_candidates:
            action = ExpandAction(ref=ref_id, policy="immediate")
            crm_actions.append(action)

        # Generate query actions if index available
        if self.index and self.store:
            action = QueryAction(
                index="default",
                predicate=List_([Atom("always", "symbol"), Atom("true", "boolean")]),
                limit=10,
            )
            crm_actions.append(action)

        # Generate create-index action if beneficial
        if self.store and self.policy_manager.evaluate_index_action(
            CreateIndexAction(name="default", type="time_key", key="timestamp"),
            self.planner_state,
        ):
            action = CreateIndexAction(
                name="time_index", type="time_key", key="timestamp"
            )
            crm_actions.append(action)

        # Generate GC actions if needed
        if self.policy_manager.evaluate_gc_action(
            GCMarkAction(target=Path("root"), reason="token_pressure"),
            self.planner_state,
        ):
            mark_action = GCMarkAction(target=Path("root"), reason="token_pressure")
            sweep_action = GCSweepAction(policy=self.config.gc_cadence)
            crm_actions.extend([mark_action, sweep_action])

        return crm_actions

    def _get_actions_for_state(self, state: Any, candidates: str) -> List[Action]:
        """Get actions for given state during search"""
        game_actions = self._generate_game_actions(state)

        if candidates == "world+crm" and self._should_enable_crm(state):
            crm_actions = self._generate_crm_actions(state)
            return game_actions + crm_actions

        return game_actions

    def _apply_action(self, state: Any, action: Action) -> Any:
        """Apply action to state and return new state"""
        if self._is_crm_action(action):
            # CRM actions modify planner state but don't change game state
            try:
                new_planner_state = self._execute_crm_action(
                    action, current_state=state
                )
                # Return original game state (CRM is orthogonal to game)
                return state
            except Exception as e:
                logger.error(f"CRM action failed: {e}")
                return state
        else:
            # Apply game action
            return self._apply_game_action(state, action)

    def _compute_reward(self, state: Any) -> float:
        """Compute reward for given state"""
        game_type = self._infer_game_type(state)

        # Base game reward
        base_reward = self._compute_game_reward(state, game_type)

        # Add CRM efficiency bonus
        crm_bonus = self._compute_crm_bonus()

        return base_reward + crm_bonus

    def _is_terminal(self, state: Any) -> bool:
        """Check if state is terminal"""
        game_type = self._infer_game_type(state)

        if game_type == GameType.MASTERMIND:
            return state.game_over
        elif game_type == GameType.BATTLESHIP:
            return state.game_over
        elif game_type == GameType.LOGIC_GRID:
            return state.solved
        elif game_type == GameType.EVENT_LOG:
            return state.goal_achieved
        elif game_type == GameType.GRIDWORLD:
            return state.at_goal
        elif game_type == GameType.CRAFTING:
            return state.objective_complete
        else:
            return False

    def _infer_game_type(self, state: Any) -> GameType:
        """Infer game type from state"""
        if isinstance(state, MastermindState):
            return GameType.MASTERMIND
        elif isinstance(state, BattleshipState):
            return GameType.BATTLESHIP
        elif isinstance(state, LogicGridState):
            return GameType.LOGIC_GRID
        elif isinstance(state, EventLogState):
            return GameType.EVENT_LOG
        elif isinstance(state, GridworldState):
            return GameType.GRIDWORLD
        elif isinstance(state, CraftingState):
            return GameType.CRAFTING
        else:
            # Try to infer from class name
            class_name = type(state).__name__.lower()
            for game_type in GameType:
                if game_type.value in class_name:
                    return game_type

            logger.warning(f"Could not infer game type for: {type(state)}")
            return GameType.MASTERMIND  # Default fallback

    def _is_crm_action(self, action: Action) -> bool:
        """Check if action is a CRM action"""
        return isinstance(
            action,
            (
                CollapseAction,
                ExpandAction,
                QueryAction,
                CreateIndexAction,
                GCMarkAction,
                GCSweepAction,
            ),
        )

    def _execute_crm_action(
        self, action: Action, current_state: Any = None
    ) -> PlannerState:
        """Execute CRM action and return new planner state"""
        # Determine game context from current state
        game_context = "unknown"
        voi_score = None

        if current_state:
            game_type = self._infer_game_type(current_state)
            game_context = game_type.value

            # Compute VOI score for this action if we have a ref
            if isinstance(action, (ExpandAction, CollapseAction)):
                voi_score = self._compute_action_voi(action, current_state)

        # Execute CRM action with telemetry context
        if isinstance(action, CollapseAction):
            return self.crm_transitions.execute_collapse(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        elif isinstance(action, ExpandAction):
            return self.crm_transitions.execute_expand(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        elif isinstance(action, QueryAction):
            return self.crm_transitions.execute_query(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        elif isinstance(action, CreateIndexAction):
            return self.crm_transitions.execute_create_index(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        elif isinstance(action, GCMarkAction):
            return self.crm_transitions.execute_gc_mark(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        elif isinstance(action, GCSweepAction):
            return self.crm_transitions.execute_gc_sweep(
                self.planner_state,
                action,
                game_context=game_context,
                voi_score=voi_score,
            )
        else:
            raise ValueError(f"Unknown CRM action: {type(action)}")

    def _compute_action_voi(self, action: Action, state: Any) -> float:
        """Compute VOI score for CRM action in current game state"""
        # Simplified VOI calculation - in practice would use more sophisticated estimation
        base_voi = 0.4

        # Boost VOI in decision-critical contexts
        if self._is_decision_critical_context(state):
            base_voi += 0.3

        # Action-specific VOI adjustments
        if isinstance(action, CollapseAction):
            # Collapse has higher VOI when memory pressure is high
            pressure = (
                self.planner_state.get_token_pressure()
                if hasattr(self.planner_state, "get_token_pressure")
                else 0.5
            )
            base_voi += pressure * 0.2
        elif isinstance(action, ExpandAction):
            # Expand has higher VOI when we need information
            base_voi += 0.1

        return min(base_voi, 1.0)  # Cap at 1.0

    def _update_planner_state(self, action: Action) -> None:
        """Update planner state after CRM action"""
        if self._is_crm_action(action):
            try:
                current_state = getattr(self, "_current_state", None)
                new_state = self._execute_crm_action(
                    action, current_state=current_state
                )
                # Update internal planner state
                self.planner_state = new_state
                logger.debug(f"Planner state updated after {type(action).__name__}")
            except Exception as e:
                logger.error(f"Failed to update planner state: {e}")

    def _compute_ref_voi(self, ref: Ref, state: Any) -> float:
        """Compute Value of Information for reference node"""
        # Simplified VOI calculation
        # In practice, would use more sophisticated VOI estimation
        base_voi = 0.5  # Default moderate value

        # Boost VOI based on game context
        if self._is_decision_critical_context(state):
            base_voi += 0.3

        # Consider ref metadata
        if hasattr(ref, "cred") and ref.cred:
            avg_cred = sum(ref.cred) / len(ref.cred)
            base_voi *= avg_cred  # Scale by credible interval

        return base_voi

    def _compute_voi_scores(self) -> Dict[str, float]:
        """Compute VOI scores for all refs in working memory"""
        voi_scores = {}
        refs = self.planner_state.get_refs_in_working_memory()

        for ref_path, ref_node in refs.items():
            voi_scores[ref_node.id] = self._compute_ref_voi(ref_node, None)

        return voi_scores

    def _is_decision_critical_context(self, state: Any) -> bool:
        """Check if current state requires critical decision making"""
        # Game-specific critical decision detection
        game_type = self._infer_game_type(state)

        if game_type == GameType.MASTERMIND:
            # Critical when few guesses remaining
            return getattr(state, "remaining_guesses", 6) <= 2
        elif game_type == GameType.BATTLESHIP:
            # Critical when low on shots
            return getattr(state, "shots_remaining", 50) <= 10
        else:
            return False

    # Game-specific action generators (simplified implementations)
    def _generate_mastermind_actions(self, state: MastermindState) -> List[Action]:
        """Generate Mastermind game actions"""
        if state.game_over:
            return []

        # Generate guess actions
        actions = []
        # Use golden seed for deterministic behavior (A5 requirement)
        golden_seed = get_game_seed("mastermind")
        game = MastermindGame(seed=golden_seed)
        suggestions = [game.suggest_next_guess(state, strategy="minimax")]

        for guess in suggestions:
            action = GameAction(
                game_type="mastermind", action_type="guess", params={"guess": guess}
            )
            actions.append(action)

        return actions

    def _generate_battleship_actions(self, state) -> List[Action]:
        """Generate Battleship game actions"""
        # Simplified - would implement proper battleship action generation
        return [
            GameAction(
                game_type="battleship", action_type="shoot", params={"coord": [0, 0]}
            )
        ]

    def _generate_logicgrid_actions(self, state) -> List[Action]:
        """Generate Logic Grid game actions"""
        return [GameAction(game_type="logic_grid", action_type="deduce", params={})]

    def _generate_eventlog_actions(self, state) -> List[Action]:
        """Generate Event Log game actions"""
        return [GameAction(game_type="event_log", action_type="query_event", params={})]

    def _generate_gridworld_actions(self, state) -> List[Action]:
        """Generate Gridworld game actions"""
        return [
            GameAction(
                game_type="gridworld", action_type="move", params={"direction": "north"}
            )
        ]

    def _generate_crafting_actions(self, state) -> List[Action]:
        """Generate Crafting game actions"""
        return [
            GameAction(
                game_type="crafting", action_type="craft", params={"item": "tool"}
            )
        ]

    def _apply_game_action(self, state: Any, action: Action) -> Any:
        """Apply game-specific action to state"""
        if isinstance(action, GameAction):
            game_type = GameType(action.game_type)

            if game_type == GameType.MASTERMIND:
                return self._apply_mastermind_action(state, action)
            # Add other game types as needed

        return state  # Fallback

    def _apply_mastermind_action(
        self, state: MastermindState, action: GameAction
    ) -> MastermindState:
        """Apply Mastermind action"""
        if action.action_type == "guess":
            # Use golden seed for deterministic behavior (A5 requirement)
            golden_seed = get_game_seed("mastermind")
            game = MastermindGame(seed=golden_seed)
            guess = action.params.get("guess", [])
            new_state, cost = game.make_guess(state, guess)
            return new_state
        return state

    def _compute_game_reward(self, state: Any, game_type: GameType) -> float:
        """Compute game-specific reward"""
        if game_type == GameType.MASTERMIND:
            if state.won:
                return 1.0
            elif state.game_over:
                return -0.5
            else:
                return 0.0

        return 0.0  # Default

    def _compute_crm_bonus(self) -> float:
        """Compute CRM efficiency bonus"""
        # Reward efficient memory usage
        pressure = self.planner_state.get_token_pressure()
        return 0.1 * (1.0 - pressure)  # Bonus for low pressure

    def _create_pass_action(self) -> Action:
        """Create pass/no-op action"""
        return GameAction(game_type="any", action_type="pass", params={})


# Export main interface
__all__ = ["GamePlanner", "GamePlannerConfig", "GameType"]
