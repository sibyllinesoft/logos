"""
IR Integration Layer for VOI-MCTS

Integrates the VOI-MCTS search system with the existing IR validator
and cognitive games infrastructure. Provides seamless interoperability
between search components and the established IR/game systems.

Key Features:
- Action translation between search and IR formats
- State canonicalization for transposition tables
- Cost vector conversion and validation
- Integration with existing dominance checking
- Game-specific action generators and evaluators
"""

import logging
from typing import Dict, List, Any, Optional, Callable, Tuple
from dataclasses import dataclass

from lrm.ir.types import Action, IRNode, Atom, List_ as IRList
from lrm.ir.validator import IRValidator, InformationValue, CostVector as IRCostVector
from lrm.ir.canonical import canonicalize_node

from .voi_mcts import CostVector as SearchCostVector, VOIMCTSSearcher, SearchConfig
from .blackwell import BlackwellPruner


logger = logging.getLogger(__name__)


@dataclass
class GameIntegrationConfig:
    """Configuration for game-specific integration"""
    game_name: str
    action_space_size: int = 50
    max_depth: int = 10
    reward_scaling: float = 1.0
    cost_scaling: Dict[str, float] = None
    
    def __post_init__(self):
        if self.cost_scaling is None:
            self.cost_scaling = {
                'time': 1.0,
                'energy': 1.0, 
                'cost': 1.0,
                'risk': 1.0
            }


class IRActionAdapter:
    """
    Adapter for converting between IR actions and search actions
    
    Handles the conversion of actions from the cognitive games to
    the format expected by VOI-MCTS, and vice versa.
    """
    
    def __init__(self):
        self.action_cache: Dict[str, Action] = {}
        self.reverse_cache: Dict[str, Any] = {}
        
    def to_ir_action(self, search_action: Any) -> Action:
        """Convert search action to IR action format"""
        
        # Handle different action types based on structure
        if hasattr(search_action, 'action_type') and hasattr(search_action, 'params'):
            action_type = search_action.action_type
            params = search_action.params or {}
            
            # Create appropriate IR action based on type
            if action_type == "expand":
                from lrm.ir.types import ExpandAction
                return ExpandAction(
                    ref=params.get('ref', 'default_ref'),
                    policy=params.get('policy', 'default')
                )
            elif action_type == "query":
                from lrm.ir.types import QueryAction
                return QueryAction(
                    index=params.get('index', 'default_index'),
                    predicate=Atom(type='string', value=params.get('predicate', 'true')),
                    limit=params.get('limit', 10)
                )
            elif action_type == "collapse":
                from lrm.ir.types import CollapseAction
                return CollapseAction(
                    target=IRList(elements=[Atom(type='string', value=params.get('target', 'default'))]),
                    summary_policy=params.get('summary_policy', 'semantic')
                )
            elif action_type == "create_index":
                from lrm.ir.types import CreateIndexAction
                return CreateIndexAction(
                    name=params.get('name', 'default_index'),
                    type=params.get('type', 'content'),
                    key=params.get('key', 'default_key')
                )
            else:
                # Generic action fallback
                return Action()
        
        # Fallback for unknown action types
        return Action()
    
    def from_ir_action(self, ir_action: Action) -> Dict[str, Any]:
        """Convert IR action to search-compatible format"""
        
        action_type = type(ir_action).__name__.lower().replace('action', '')
        params = {}
        
        # Extract parameters based on action type
        if hasattr(ir_action, '__dict__'):
            for key, value in ir_action.__dict__.items():
                if value is not None:
                    params[key] = value
        
        return {
            'action_type': action_type,
            'params': params,
            'original': ir_action
        }


class CostVectorAdapter:
    """Adapter for converting between cost vector formats"""
    
    @staticmethod
    def ir_to_search(ir_cost: IRCostVector) -> SearchCostVector:
        """Convert IR cost vector to search cost vector"""
        return SearchCostVector(
            delta_t=ir_cost.delta_t,
            delta_e=ir_cost.delta_e,
            delta_cost=ir_cost.delta_cost,
            delta_risk=ir_cost.delta_risk
        )
    
    @staticmethod
    def search_to_ir(search_cost: SearchCostVector) -> IRCostVector:
        """Convert search cost vector to IR cost vector"""
        return IRCostVector(
            delta_t=search_cost.delta_t,
            delta_e=search_cost.delta_e,
            delta_cost=search_cost.delta_cost,
            delta_risk=search_cost.delta_risk
        )


class GameStateAdapter:
    """
    Adapter for converting between game states and search states
    
    Handles the representation of cognitive game states in a format
    suitable for VOI-MCTS search and transposition tables.
    """
    
    def __init__(self, game_name: str):
        self.game_name = game_name
        self.state_cache: Dict[str, Any] = {}
        
    def to_canonical_state(self, game_state: Any) -> str:
        """Convert game state to canonical string representation"""
        
        try:
            # Try to use IR canonicalization if the state is an IR node
            if isinstance(game_state, IRNode):
                return canonicalize_node(game_state)
            
            # Handle dictionary states
            elif isinstance(game_state, dict):
                return self._canonicalize_dict_state(game_state)
            
            # Handle list states
            elif isinstance(game_state, (list, tuple)):
                return self._canonicalize_list_state(game_state)
            
            # Handle simple states
            else:
                return str(game_state)
                
        except Exception as e:
            logger.warning(f"Canonicalization failed for {self.game_name}: {e}")
            return f"({self.game_name}_state {str(game_state)})"
    
    def _canonicalize_dict_state(self, state: dict) -> str:
        """Canonicalize dictionary state"""
        items = []
        for key in sorted(state.keys()):
            value = state[key]
            if isinstance(value, dict):
                value_str = self._canonicalize_dict_state(value)
            elif isinstance(value, (list, tuple)):
                value_str = self._canonicalize_list_state(value)
            else:
                value_str = str(value)
            items.append(f"{key} {value_str}")
        return f"(state {' '.join(items)})"
    
    def _canonicalize_list_state(self, state: list) -> str:
        """Canonicalize list state"""
        items = []
        for item in state:
            if isinstance(item, dict):
                item_str = self._canonicalize_dict_state(item)
            elif isinstance(item, (list, tuple)):
                item_str = self._canonicalize_list_state(item)
            else:
                item_str = str(item)
            items.append(item_str)
        return f"(list {' '.join(items)})"


class VOIMCTSGameIntegrator:
    """
    Main integration class for connecting VOI-MCTS with cognitive games
    
    Provides a unified interface for running VOI-MCTS search on any
    of the six cognitive games from Phase 2.
    """
    
    def __init__(self, game_config: GameIntegrationConfig, search_config: SearchConfig):
        self.game_config = game_config
        self.search_config = search_config
        
        # Adapters
        self.action_adapter = IRActionAdapter()
        self.cost_adapter = CostVectorAdapter()
        self.state_adapter = GameStateAdapter(game_config.game_name)
        
        # IR integration
        self.ir_validator = IRValidator(
            enable_blackwell=search_config.enable_blackwell,
            enable_monotonicity=True
        )
        
        # VOI-MCTS searcher
        self.searcher = VOIMCTSSearcher(search_config)
        
        logger.info(f"VOIMCTSGameIntegrator initialized for {game_config.game_name}")
    
    def create_game_functions(self, game_oracle: Any) -> Tuple[Callable, Callable, Callable, Callable]:
        """
        Create game-specific functions for VOI-MCTS search
        
        Args:
            game_oracle: Game-specific oracle implementation
            
        Returns:
            Tuple of (action_generator, reward_function, transition_function, terminal_check)
        """
        
        def action_generator(state: Any) -> List[Action]:
            """Generate available actions for the current state"""
            try:
                # Get actions from game oracle
                if hasattr(game_oracle, 'get_available_actions'):
                    game_actions = game_oracle.get_available_actions(state)
                else:
                    # Fallback: generate standard cognitive operations
                    game_actions = self._generate_default_actions(state)
                
                # Convert to IR actions
                ir_actions = []
                for action in game_actions:
                    try:
                        ir_action = self.action_adapter.to_ir_action(action)
                        ir_actions.append(ir_action)
                    except Exception as e:
                        logger.debug(f"Failed to convert action {action}: {e}")
                
                return ir_actions[:self.game_config.action_space_size]  # Limit action space
                
            except Exception as e:
                logger.error(f"Action generation failed: {e}")
                return []
        
        def reward_function(state: Any) -> float:
            """Compute reward for the current state"""
            try:
                if hasattr(game_oracle, 'evaluate_state'):
                    reward = game_oracle.evaluate_state(state)
                elif hasattr(game_oracle, 'get_reward'):
                    reward = game_oracle.get_reward(state)
                else:
                    # Fallback: simple heuristic based on state complexity
                    reward = self._compute_default_reward(state)
                
                return reward * self.game_config.reward_scaling
                
            except Exception as e:
                logger.error(f"Reward computation failed: {e}")
                return 0.0
        
        def transition_function(state: Any, action: Action) -> Any:
            """Apply action to state and return next state"""
            try:
                # Validate action first
                self.ir_validator.validate_node(action)
                
                if hasattr(game_oracle, 'apply_action'):
                    next_state = game_oracle.apply_action(state, action)
                elif hasattr(game_oracle, 'transition'):
                    next_state = game_oracle.transition(state, action)
                else:
                    # Fallback: simple state transformation
                    next_state = self._apply_default_transition(state, action)
                
                return next_state
                
            except Exception as e:
                logger.error(f"Transition failed for action {action}: {e}")
                return state  # Return original state on failure
        
        def terminal_check(state: Any) -> bool:
            """Check if state is terminal"""
            try:
                if hasattr(game_oracle, 'is_terminal'):
                    return game_oracle.is_terminal(state)
                elif hasattr(game_oracle, 'is_solved'):
                    return game_oracle.is_solved(state)
                else:
                    # Fallback: check for maximum depth
                    return self._is_default_terminal(state)
                
            except Exception as e:
                logger.error(f"Terminal check failed: {e}")
                return False
        
        return action_generator, reward_function, transition_function, terminal_check
    
    def search(self, initial_state: Any, game_oracle: Any) -> Tuple[Action, Dict[str, Any]]:
        """
        Execute VOI-MCTS search on a cognitive game
        
        Args:
            initial_state: Initial game state
            game_oracle: Game-specific oracle
            
        Returns:
            Tuple of (best_action, search_statistics)
        """
        
        # Create game functions
        action_gen, reward_fn, transition_fn, terminal_fn = self.create_game_functions(game_oracle)
        
        # Execute search
        root_node, search_stats = self.searcher.search(
            initial_state, action_gen, reward_fn, transition_fn, terminal_fn
        )
        
        # Get best action
        best_action = self.searcher.get_best_action()
        
        # Enhance statistics with integration info
        search_stats.update({
            'game_name': self.game_config.game_name,
            'ir_validation_stats': self.ir_validator.get_validation_stats(),
            'action_conversion_attempts': len(self.action_adapter.action_cache),
            'state_canonicalization_cache_size': len(self.state_adapter.state_cache)
        })
        
        return best_action, search_stats
    
    def _generate_default_actions(self, state: Any) -> List[Dict[str, Any]]:
        """Generate default set of cognitive operations"""
        actions = []
        
        # Expand actions
        for i in range(3):
            actions.append({
                'action_type': 'expand',
                'params': {'ref': f'ref_{i}', 'policy': 'default'}
            })
        
        # Query actions  
        for i in range(2):
            actions.append({
                'action_type': 'query',
                'params': {'index': f'index_{i}', 'predicate': f'pred_{i}'}
            })
        
        # Collapse actions
        actions.append({
            'action_type': 'collapse',
            'params': {'target': 'current_node', 'summary_policy': 'semantic'}
        })
        
        return actions
    
    def _compute_default_reward(self, state: Any) -> float:
        """Compute default reward based on state heuristics"""
        # Simple heuristic: reward progress and information gain
        state_str = str(state)
        complexity = len(state_str) / 1000.0  # Normalize by typical state size
        return min(1.0, complexity)  # Cap at 1.0
    
    def _apply_default_transition(self, state: Any, action: Action) -> Any:
        """Apply default state transition"""
        # Simple transformation: create new state with action applied
        if hasattr(state, '__dict__'):
            new_state = type(state)(**state.__dict__)
            # Add action signature to state
            if hasattr(new_state, 'history'):
                new_state.history.append(str(action))
            else:
                new_state.action_history = [str(action)]
            return new_state
        else:
            return state
    
    def _is_default_terminal(self, state: Any) -> bool:
        """Default terminal check"""
        # Terminal if state has been transformed too many times
        if hasattr(state, 'action_history'):
            return len(state.action_history) >= self.game_config.max_depth
        elif hasattr(state, 'history'):
            return len(state.history) >= self.game_config.max_depth
        else:
            return False


def create_game_integrator(game_name: str, **kwargs) -> VOIMCTSGameIntegrator:
    """
    Factory function for creating game-specific integrators
    
    Args:
        game_name: Name of the cognitive game
        **kwargs: Additional configuration parameters
        
    Returns:
        Configured VOIMCTSGameIntegrator instance
    """
    
    # Game-specific configurations
    game_configs = {
        'mastermind': GameIntegrationConfig(
            game_name='mastermind',
            action_space_size=30,
            max_depth=15,
            reward_scaling=1.0
        ),
        'battleship': GameIntegrationConfig(
            game_name='battleship', 
            action_space_size=40,
            max_depth=20,
            reward_scaling=1.2
        ),
        'logicgrid': GameIntegrationConfig(
            game_name='logicgrid',
            action_space_size=25,
            max_depth=12,
            reward_scaling=0.8
        ),
        'eventlog': GameIntegrationConfig(
            game_name='eventlog',
            action_space_size=50,
            max_depth=25,
            reward_scaling=1.1
        ),
        'gridworld': GameIntegrationConfig(
            game_name='gridworld',
            action_space_size=20,
            max_depth=30,
            reward_scaling=0.9
        ),
        'crafting': GameIntegrationConfig(
            game_name='crafting',
            action_space_size=35,
            max_depth=18,
            reward_scaling=1.3
        )
    }
    
    # Get game config
    game_config = game_configs.get(game_name, GameIntegrationConfig(game_name=game_name))
    
    # Override with provided parameters
    for key, value in kwargs.items():
        if hasattr(game_config, key):
            setattr(game_config, key, value)
    
    # Create search config
    search_config = SearchConfig(
        c_puct=1.0,
        beta=0.3,
        eta=0.2,
        lambda_step=0.1,
        lambda_bytes=1e-5,
        lambda_comp=1e-4,
        max_simulations=1000,
        time_limit=30.0,
        enable_blackwell=True,
        enable_transposition=True,
        enable_budget_control=True
    )
    
    return VOIMCTSGameIntegrator(game_config, search_config)