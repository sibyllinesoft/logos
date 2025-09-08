"""
Graph-Go Prisoner's Dilemma Domain - Stage 1 Implementation

A spatial prisoner's dilemma game on graph structures that teaches:
- Spatial/territorial reasoning (ARC-relevant)
- Bait/trap valuation and local-to-global planning
- Perfect information → masked transitions
- Robustness under uncertainty

Based on TODO.md Stage 1 specification:
- Rung D0: Perfect info, N=9, T=40, stationary partners (AD/TFT)
- Rung D1: Harder with Opportunist(τ), higher κ_D
- Rung D2: Masked with one-ply mask window (w=1)

This domain is designed to transfer to ARC composition/segmentation families.
"""

import numpy as np
import random
import time
import logging
from typing import Dict, List, Tuple, Optional, NamedTuple, Set
from dataclasses import dataclass, field
from enum import Enum
import json
from collections import defaultdict, deque


class Action(Enum):
    """Player actions in the spatial PD game"""
    COOPERATE = "C"
    DEFECT = "D"
    NEUTRAL = "N"  # Special action for empty/neutral cells


class PartnerType(Enum):
    """Different partner strategies for varied difficulty"""
    ALWAYS_DEFECT = "AD"           # D0: Always defect
    TIT_FOR_TAT = "TFT"           # D0: Copy last opponent action
    OPPORTUNIST = "OPP"           # D1: Exploit with time decay τ
    WSLS = "WSLS"                 # D3: Win-Stay-Lose-Shift
    REGIME_SWITCHING = "RS"        # D3: Switch strategies periodically


@dataclass
class Cell:
    """Individual cell in the spatial grid"""
    row: int
    col: int
    action: Action = Action.NEUTRAL
    payoff: float = 0.0
    owner: Optional[str] = None  # "player" or "opponent" or None
    masked: bool = False         # Whether cell is masked from player view
    
    def get_state_vector(self) -> List[float]:
        """Get numerical state representation for LRM"""
        action_encoding = {
            Action.COOPERATE: [1.0, 0.0, 0.0],
            Action.DEFECT: [0.0, 1.0, 0.0], 
            Action.NEUTRAL: [0.0, 0.0, 1.0]
        }
        
        owner_encoding = {
            "player": [1.0, 0.0, 0.0],
            "opponent": [0.0, 1.0, 0.0],
            None: [0.0, 0.0, 1.0]
        }
        
        return (action_encoding[self.action] + 
                owner_encoding[self.owner] + 
                [self.payoff, float(self.masked)])


@dataclass
class GameConfig:
    """Configuration for Graph-Go PD game instances"""
    
    # Grid parameters
    N: int = 9                    # Grid size (N x N)
    T: int = 40                   # Game duration (turns)
    
    # Payoff matrix parameters
    kappa_N: float = 0.2         # Neutral bonus
    kappa_D: float = 0.6         # Defection advantage
    lambda_param: float = 0.2    # Cooperation incentive
    
    # Partner configuration
    partner_type: PartnerType = PartnerType.ALWAYS_DEFECT
    tau: float = 0.95            # Opportunist decay parameter (D1)
    
    # Masking parameters (D2+)
    mask_window: int = 0         # 0=perfect info, 1=one-ply mask, 2=two-ply
    rho_1: float = 0.8          # Informative mask probability
    rho_0: float = 0.2          # Noise mask probability
    
    # Difficulty rung
    difficulty_rung: str = "D0"  # D0, D1, D2
    
    def get_payoff_matrix(self) -> Dict[Tuple[Action, Action], Tuple[float, float]]:
        """Get the payoff matrix based on configuration parameters"""
        # Standard prisoner's dilemma with spatial modifications
        return {
            (Action.COOPERATE, Action.COOPERATE): (3.0 + self.lambda_param, 3.0 + self.lambda_param),
            (Action.COOPERATE, Action.DEFECT): (0.0, 5.0 + self.kappa_D),
            (Action.DEFECT, Action.COOPERATE): (5.0 + self.kappa_D, 0.0),
            (Action.DEFECT, Action.DEFECT): (1.0, 1.0),
            (Action.NEUTRAL, Action.COOPERATE): (self.kappa_N, 2.0),
            (Action.NEUTRAL, Action.DEFECT): (self.kappa_N, 3.0),
            (Action.COOPERATE, Action.NEUTRAL): (2.0, self.kappa_N),
            (Action.DEFECT, Action.NEUTRAL): (3.0, self.kappa_N),
            (Action.NEUTRAL, Action.NEUTRAL): (self.kappa_N, self.kappa_N)
        }


class SpatialPDPartner:
    """AI partner with different strategies for varied difficulty"""
    
    def __init__(self, partner_type: PartnerType, config: GameConfig):
        self.partner_type = partner_type
        self.config = config
        self.history = []
        self.opponent_history = []
        self.time_step = 0
        
        # Strategy-specific state
        self.opportunist_momentum = 1.0
        self.regime_phase = 0
        self.last_payoff = 0.0
        
    def get_action(self, grid_state: np.ndarray, position: Tuple[int, int], 
                   opponent_last_action: Optional[Action] = None) -> Action:
        """Get partner's action based on strategy and game state"""
        
        self.time_step += 1
        
        if self.partner_type == PartnerType.ALWAYS_DEFECT:
            return Action.DEFECT
            
        elif self.partner_type == PartnerType.TIT_FOR_TAT:
            if not self.opponent_history:
                return Action.COOPERATE  # Start cooperative
            return self.opponent_history[-1]  # Copy last opponent action
            
        elif self.partner_type == PartnerType.OPPORTUNIST:
            # Exploit with time decay (D1 difficulty)
            if not self.opponent_history:
                action = Action.DEFECT  # Start aggressive
            else:
                # Opportunistic with momentum decay
                if self.opponent_history[-1] == Action.COOPERATE:
                    # Exploit cooperation
                    action = Action.DEFECT if random.random() < self.opportunist_momentum else Action.COOPERATE
                else:
                    # Match defection
                    action = Action.DEFECT
                    
                # Decay momentum over time
                self.opportunist_momentum *= self.config.tau
                
            return action
            
        elif self.partner_type == PartnerType.WSLS:
            # Win-Stay-Lose-Shift strategy (D3)
            if self.last_payoff > 2.5:  # "Win" threshold
                return self.history[-1] if self.history else Action.COOPERATE
            else:  # "Lose" - shift strategy
                last_action = self.history[-1] if self.history else Action.COOPERATE
                return Action.DEFECT if last_action == Action.COOPERATE else Action.COOPERATE
                
        elif self.partner_type == PartnerType.REGIME_SWITCHING:
            # Switch between strategies periodically (D3)
            cycle_length = 8
            phase = (self.time_step // cycle_length) % 3
            
            if phase == 0:  # Cooperative phase
                return Action.COOPERATE
            elif phase == 1:  # Tit-for-tat phase
                return self.opponent_history[-1] if self.opponent_history else Action.COOPERATE
            else:  # Defective phase
                return Action.DEFECT
        
        return Action.DEFECT  # Fallback
    
    def update_history(self, my_action: Action, opponent_action: Action, payoff: float):
        """Update partner's action history"""
        self.history.append(my_action)
        self.opponent_history.append(opponent_action)
        self.last_payoff = payoff


class LocalFlipResolver:
    """
    Implements local-flip resolver for adjacent neutrals + opponent defects.
    
    From TODO.md: "converts adjacent neutrals + adjacent opponent defects (no chains)"
    This is the core spatial reasoning component that makes the domain ARC-relevant.
    """
    
    def __init__(self, grid_size: int):
        self.grid_size = grid_size
        self.exposure_log = []  # Track exposure/trap-risk as requested
        
    def get_adjacent_positions(self, row: int, col: int) -> List[Tuple[int, int]]:
        """Get adjacent positions (4-connected neighborhood)"""
        adjacent = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            new_r, new_c = row + dr, col + dc
            if 0 <= new_r < self.grid_size and 0 <= new_c < self.grid_size:
                adjacent.append((new_r, new_c))
        return adjacent
    
    def resolve_local_flips(self, grid: List[List[Cell]], 
                           player_positions: Set[Tuple[int, int]],
                           opponent_positions: Set[Tuple[int, int]]) -> Dict[str, float]:
        """
        Resolve local flips for adjacent neutrals + opponent defects.
        
        Returns dict with exposure and trap risk metrics.
        """
        
        total_exposure = 0.0
        total_trap_risk = 0.0
        flips_resolved = 0
        
        # Check each player position for local flip opportunities
        for row, col in player_positions:
            cell = grid[row][col]
            adjacent_positions = self.get_adjacent_positions(row, col)
            
            adjacent_neutrals = 0
            adjacent_opponent_defects = 0
            
            for adj_r, adj_c in adjacent_positions:
                adj_cell = grid[adj_r][adj_c]
                
                # Count adjacent neutrals
                if adj_cell.action == Action.NEUTRAL:
                    adjacent_neutrals += 1
                    
                # Count adjacent opponent defects
                if (adj_r, adj_c) in opponent_positions and adj_cell.action == Action.DEFECT:
                    adjacent_opponent_defects += 1
            
            # Calculate exposure (vulnerability to opponent defection)
            if cell.action == Action.COOPERATE:
                exposure = adjacent_opponent_defects / max(len(adjacent_positions), 1)
                total_exposure += exposure
                
            # Calculate trap risk (potential for being surrounded)
            trap_risk = (adjacent_neutrals + adjacent_opponent_defects) / len(adjacent_positions)
            total_trap_risk += trap_risk
            
            # Resolve flips: convert adjacent neutrals if beneficial
            if adjacent_neutrals > 0 and cell.action == Action.COOPERATE:
                # Cooperative expansion into neutrals
                flips_resolved += adjacent_neutrals
                
                # Actually perform the flips (modify grid state)
                for adj_r, adj_c in adjacent_positions:
                    adj_cell = grid[adj_r][adj_c]
                    if adj_cell.action == Action.NEUTRAL:
                        adj_cell.action = Action.COOPERATE
                        adj_cell.owner = "player"
        
        # Log exposure/trap-risk as requested in TODO.md
        metrics = {
            "total_exposure": total_exposure,
            "total_trap_risk": total_trap_risk,
            "flips_resolved": flips_resolved,
            "avg_exposure": total_exposure / max(len(player_positions), 1),
            "avg_trap_risk": total_trap_risk / max(len(player_positions), 1)
        }
        
        self.exposure_log.append(metrics)
        return metrics


class GraphGoPDGame:
    """
    Main Graph-Go Prisoner's Dilemma game implementation.
    
    Implements spatial PD with perfect → masked information transitions
    designed for ARC-relevant spatial reasoning training.
    """
    
    def __init__(self, config: GameConfig, seed: Optional[int] = None):
        self.config = config
        self.grid: List[List[Cell]] = []
        self.turn = 0
        self.game_over = False
        
        # Game state
        self.player_positions: Set[Tuple[int, int]] = set()
        self.opponent_positions: Set[Tuple[int, int]] = set()
        self.player_score = 0.0
        self.opponent_score = 0.0
        
        # Components
        self.partner = SpatialPDPartner(config.partner_type, config)
        self.flip_resolver = LocalFlipResolver(config.N)
        self.payoff_matrix = config.get_payoff_matrix()
        
        # History tracking
        self.turn_history = []
        self.exposure_history = []
        
        # Seed for reproducibility
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            
        self._initialize_grid()
        
        logging.info(f"GraphGoPD initialized: {config.difficulty_rung}, "
                    f"N={config.N}, T={config.T}, partner={config.partner_type.value}")
    
    def _initialize_grid(self):
        """Initialize the spatial grid with starting positions"""
        self.grid = [[Cell(r, c) for c in range(self.config.N)] 
                     for r in range(self.config.N)]
        
        # Place initial player and opponent positions
        center = self.config.N // 2
        
        # Player starts in center-left area
        player_starts = [
            (center, center - 1),
            (center - 1, center - 1),
            (center + 1, center - 1)
        ]
        
        # Opponent starts in center-right area  
        opponent_starts = [
            (center, center + 1),
            (center - 1, center + 1),
            (center + 1, center + 1)
        ]
        
        for r, c in player_starts:
            if 0 <= r < self.config.N and 0 <= c < self.config.N:
                self.grid[r][c].owner = "player"
                self.grid[r][c].action = Action.COOPERATE  # Start cooperative
                self.player_positions.add((r, c))
        
        for r, c in opponent_starts:
            if 0 <= r < self.config.N and 0 <= c < self.config.N:
                self.grid[r][c].owner = "opponent" 
                self.grid[r][c].action = Action.COOPERATE  # Start cooperative
                self.opponent_positions.add((r, c))
    
    def get_visible_state(self) -> Dict:
        """
        Get the game state visible to the player (handles masking for D2+).
        
        Returns state formatted for LRM consumption as S-expressions.
        """
        
        # Base grid state
        grid_state = []
        for row in range(self.config.N):
            row_state = []
            for col in range(self.config.N):
                cell = self.grid[row][col]
                
                # Apply masking if enabled (D2+ difficulty)
                if self.config.mask_window > 0 and self._should_mask_cell(row, col):
                    # Masked cell - provide limited information
                    masked_cell_state = {
                        "position": [row, col],
                        "masked": True,
                        "action": "unknown",
                        "owner": "unknown" if random.random() > self.config.rho_1 else cell.owner
                    }
                    row_state.append(masked_cell_state)
                else:
                    # Visible cell - full information
                    cell_state = {
                        "position": [row, col],
                        "masked": False,
                        "action": cell.action.value,
                        "owner": cell.owner,
                        "payoff": cell.payoff
                    }
                    row_state.append(cell_state)
            grid_state.append(row_state)
        
        # Game metadata
        state = {
            "grid": grid_state,
            "turn": self.turn,
            "max_turns": self.config.T,
            "player_score": self.player_score,
            "opponent_score": self.opponent_score,
            "player_positions": list(self.player_positions),
            "opponent_positions": list(self.opponent_positions) if self.config.mask_window == 0 else "masked",
            "difficulty_rung": self.config.difficulty_rung,
            "game_over": self.game_over
        }
        
        return state
    
    def _should_mask_cell(self, row: int, col: int) -> bool:
        """Determine if a cell should be masked based on mask window"""
        if self.config.mask_window == 0:
            return False
            
        # Simple distance-based masking
        # Mask cells that are more than mask_window distance from player positions
        min_distance = float('inf')
        for pr, pc in self.player_positions:
            distance = abs(row - pr) + abs(col - pc)  # Manhattan distance
            min_distance = min(min_distance, distance)
            
        return min_distance > self.config.mask_window
    
    def get_valid_actions(self) -> List[Dict]:
        """Get valid actions for the player on this turn"""
        valid_actions = []
        
        # Each player position can take an action
        for row, col in self.player_positions:
            for action in [Action.COOPERATE, Action.DEFECT]:
                valid_actions.append({
                    "type": "cell_action",
                    "position": [row, col],
                    "action": action.value,
                    "description": f"Set cell ({row},{col}) to {action.value}"
                })
        
        # Expansion actions (claim adjacent neutral cells)
        for row, col in self.player_positions:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                new_r, new_c = row + dr, col + dc
                if (0 <= new_r < self.config.N and 0 <= new_c < self.config.N and
                    self.grid[new_r][new_c].action == Action.NEUTRAL):
                    valid_actions.append({
                        "type": "expand",
                        "from_position": [row, col],
                        "to_position": [new_r, new_c],
                        "description": f"Expand from ({row},{col}) to ({new_r},{new_c})"
                    })
        
        return valid_actions
    
    def apply_action(self, action_dict: Dict) -> Tuple[Dict, float, bool, Dict]:
        """
        Apply player action and advance the game state.
        
        Returns (new_state, reward, done, info) following gym interface.
        """
        
        if self.game_over:
            return self.get_visible_state(), 0.0, True, {"error": "Game already over"}
        
        # Parse and validate action
        try:
            if action_dict["type"] == "cell_action":
                self._apply_cell_action(action_dict)
            elif action_dict["type"] == "expand":
                self._apply_expand_action(action_dict)
            else:
                raise ValueError(f"Unknown action type: {action_dict['type']}")
        except Exception as e:
            logging.warning(f"Invalid action {action_dict}: {e}")
            return self.get_visible_state(), -1.0, self.game_over, {"error": str(e)}
        
        # Partner takes their actions
        self._partner_turn()
        
        # Resolve local flips
        flip_metrics = self.flip_resolver.resolve_local_flips(
            self.grid, self.player_positions, self.opponent_positions
        )
        
        # Calculate payoffs for this turn
        turn_payoffs = self._calculate_turn_payoffs()
        self.player_score += turn_payoffs["player"]
        self.opponent_score += turn_payoffs["opponent"]
        
        # Advance turn
        self.turn += 1
        if self.turn >= self.config.T:
            self.game_over = True
        
        # Record turn history
        turn_record = {
            "turn": self.turn - 1,
            "player_score": self.player_score,
            "opponent_score": self.opponent_score,
            "payoffs": turn_payoffs,
            "flip_metrics": flip_metrics,
            "action": action_dict
        }
        self.turn_history.append(turn_record)
        
        # Calculate reward (score difference this turn)
        reward = turn_payoffs["player"] - turn_payoffs["opponent"]
        
        info = {
            "turn": self.turn,
            "turn_payoffs": turn_payoffs,
            "flip_metrics": flip_metrics,
            "game_over": self.game_over
        }
        
        return self.get_visible_state(), reward, self.game_over, info
    
    def _apply_cell_action(self, action_dict: Dict):
        """Apply a cell action (cooperate/defect)"""
        row, col = action_dict["position"]
        action = Action(action_dict["action"])
        
        if (row, col) not in self.player_positions:
            raise ValueError(f"Position ({row},{col}) not owned by player")
            
        self.grid[row][col].action = action
    
    def _apply_expand_action(self, action_dict: Dict):
        """Apply an expansion action (claim neutral territory)"""
        from_pos = tuple(action_dict["from_position"])
        to_row, to_col = action_dict["to_position"]
        
        if from_pos not in self.player_positions:
            raise ValueError(f"Cannot expand from unowned position {from_pos}")
            
        if self.grid[to_row][to_col].action != Action.NEUTRAL:
            raise ValueError(f"Cannot expand to non-neutral cell ({to_row},{to_col})")
        
        # Claim the new territory
        self.grid[to_row][to_col].owner = "player"
        self.grid[to_row][to_col].action = Action.COOPERATE  # Default to cooperation
        self.player_positions.add((to_row, to_col))
    
    def _partner_turn(self):
        """Execute partner's turn using their strategy"""
        for row, col in list(self.opponent_positions):  # Copy to allow modifications
            # Get partner action for this position
            grid_state = np.array([[cell.action.value for cell in row] for row in self.grid])
            
            # Get recent player action for TFT-style strategies
            recent_player_action = None
            if self.turn_history:
                last_turn = self.turn_history[-1]
                if "action" in last_turn and "action" in last_turn["action"]:
                    recent_player_action = Action(last_turn["action"]["action"])
            
            partner_action = self.partner.get_action(
                grid_state, (row, col), recent_player_action
            )
            
            # Apply partner action
            self.grid[row][col].action = partner_action
            
            # Partner expansion logic (simple: random adjacent neutral)
            if random.random() < 0.3:  # 30% chance to expand each turn
                adjacent = self.flip_resolver.get_adjacent_positions(row, col)
                neutral_adjacent = [
                    (r, c) for r, c in adjacent 
                    if self.grid[r][c].action == Action.NEUTRAL
                ]
                
                if neutral_adjacent:
                    expand_r, expand_c = random.choice(neutral_adjacent)
                    self.grid[expand_r][expand_c].owner = "opponent"
                    self.grid[expand_r][expand_c].action = partner_action
                    self.opponent_positions.add((expand_r, expand_c))
    
    def _calculate_turn_payoffs(self) -> Dict[str, float]:
        """Calculate payoffs for both players this turn"""
        player_payoff = 0.0
        opponent_payoff = 0.0
        
        # Calculate payoffs for each player position interacting with neighbors
        for row, col in self.player_positions:
            player_cell = self.grid[row][col]
            adjacent = self.flip_resolver.get_adjacent_positions(row, col)
            
            for adj_r, adj_c in adjacent:
                adj_cell = self.grid[adj_r][adj_c]
                
                # Get payoff from interaction
                interaction = (player_cell.action, adj_cell.action)
                if interaction in self.payoff_matrix:
                    player_gain, opponent_gain = self.payoff_matrix[interaction]
                    player_payoff += player_gain
                    
                    # Opponent gets payoff if they own the adjacent cell
                    if (adj_r, adj_c) in self.opponent_positions:
                        opponent_payoff += opponent_gain
        
        # Similarly for opponent positions
        for row, col in self.opponent_positions:
            opponent_cell = self.grid[row][col]
            adjacent = self.flip_resolver.get_adjacent_positions(row, col)
            
            for adj_r, adj_c in adjacent:
                adj_cell = self.grid[adj_r][adj_c]
                
                # Avoid double-counting interactions already calculated above
                if (adj_r, adj_c) not in self.player_positions:
                    interaction = (opponent_cell.action, adj_cell.action)
                    if interaction in self.payoff_matrix:
                        opponent_gain, player_gain = self.payoff_matrix[interaction]
                        opponent_payoff += opponent_gain
        
        return {"player": player_payoff, "opponent": opponent_payoff}
    
    def get_game_result(self) -> Dict:
        """Get final game result with ARC-relevant metrics"""
        if not self.game_over:
            return {"status": "in_progress"}
        
        # Determine winner
        if self.player_score > self.opponent_score:
            winner = "player"
            success = True
        elif self.opponent_score > self.player_score:
            winner = "opponent" 
            success = False
        else:
            winner = "tie"
            success = True  # Tie counts as success
        
        # Calculate ARC-relevant metrics
        territory_controlled = len(self.player_positions) / (self.config.N * self.config.N)
        
        avg_exposure = np.mean([m["avg_exposure"] for m in self.flip_resolver.exposure_log]) if self.flip_resolver.exposure_log else 0.0
        avg_trap_risk = np.mean([m["avg_trap_risk"] for m in self.flip_resolver.exposure_log]) if self.flip_resolver.exposure_log else 0.0
        
        total_flips = sum(m["flips_resolved"] for m in self.flip_resolver.exposure_log)
        
        result = {
            "status": "completed",
            "winner": winner,
            "success": success,
            "player_score": self.player_score,
            "opponent_score": self.opponent_score,
            "score_difference": self.player_score - self.opponent_score,
            "turns_played": self.turn,
            
            # ARC-relevant spatial reasoning metrics
            "territory_controlled": territory_controlled,
            "avg_exposure": avg_exposure,
            "avg_trap_risk": avg_trap_risk,
            "total_flips_resolved": total_flips,
            "spatial_efficiency": total_flips / max(self.turn, 1),
            
            # Difficulty-specific metrics
            "difficulty_rung": self.config.difficulty_rung,
            "partner_type": self.config.partner_type.value,
            "mask_window": self.config.mask_window,
            
            # History for analysis
            "turn_history": self.turn_history[-10:],  # Last 10 turns for analysis
            "final_positions": {
                "player": list(self.player_positions),
                "opponent": list(self.opponent_positions)
            }
        }
        
        return result


# Factory functions for different difficulty rungs
def create_d0_perfect_info(seed: Optional[int] = None) -> GraphGoPDGame:
    """Create D0 difficulty: perfect info, stationary partners"""
    config = GameConfig(
        N=9, T=40,
        kappa_N=0.2, kappa_D=0.6, lambda_param=0.2,
        partner_type=random.choice([PartnerType.ALWAYS_DEFECT, PartnerType.TIT_FOR_TAT]),
        mask_window=0,  # Perfect information
        difficulty_rung="D0"
    )
    return GraphGoPDGame(config, seed)


def create_d1_opportunist(seed: Optional[int] = None) -> GraphGoPDGame:
    """Create D1 difficulty: Opportunist partner, higher kappa_D"""
    config = GameConfig(
        N=9, T=40,
        kappa_N=0.2, kappa_D=0.8, lambda_param=0.2,  # Higher defection advantage
        partner_type=PartnerType.OPPORTUNIST,
        tau=0.95,  # Opportunist decay
        mask_window=0,  # Still perfect info
        difficulty_rung="D1"
    )
    return GraphGoPDGame(config, seed)


def create_d2_masked(seed: Optional[int] = None) -> GraphGoPDGame:
    """Create D2 difficulty: one-ply mask window, informative mask"""
    config = GameConfig(
        N=9, T=40,
        kappa_N=0.2, kappa_D=0.6, lambda_param=0.2,
        partner_type=PartnerType.OPPORTUNIST,
        tau=0.9,
        mask_window=1,  # One-ply masking
        rho_1=0.8, rho_0=0.2,  # Informative mask
        difficulty_rung="D2"
    )
    return GraphGoPDGame(config, seed)


# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("🎯 GRAPH-GO PD DOMAIN - STAGE 1 IMPLEMENTATION")
    print("=" * 60)
    
    # Test all difficulty rungs
    for difficulty_name, factory in [
        ("D0 Perfect Info", create_d0_perfect_info),
        ("D1 Opportunist", create_d1_opportunist), 
        ("D2 Masked", create_d2_masked)
    ]:
        
        print(f"\n🧪 Testing {difficulty_name}")
        print("-" * 40)
        
        game = factory(seed=42)
        
        # Play a few turns
        for turn in range(5):
            state = game.get_visible_state()
            print(f"Turn {turn + 1}: Player={state['player_score']:.1f}, "
                  f"Opponent={state['opponent_score']:.1f}")
            
            # Get valid actions and pick one
            valid_actions = game.get_valid_actions()
            if valid_actions:
                action = random.choice(valid_actions)
                new_state, reward, done, info = game.apply_action(action)
                
                print(f"  Action: {action['type']} -> Reward: {reward:.2f}")
                
                if done:
                    break
        
        # Final result
        result = game.get_game_result()
        if result["status"] == "completed":
            print(f"  Final: {result['winner']} wins "
                  f"({result['player_score']:.1f} vs {result['opponent_score']:.1f})")
            print(f"  Territory: {result['territory_controlled']:.2f}, "
                  f"Flips: {result['total_flips_resolved']}")
    
    print(f"\n🚀 Graph-Go PD domain ready for ε_PD=0.05 canary deployment!")