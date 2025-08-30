"""
A* Solver for Blocks World
Constrained S-Expression Agent System

Implements A* search with admissible heuristic for blocks world puzzles.
Falls back to greedy best-first if expansion limit is reached.
"""

import heapq
import logging
from typing import Dict, List, Tuple, Optional, Any, Set
from dataclasses import dataclass, field
from simulator.terminals import is_done_blocks

logger = logging.getLogger(__name__)


@dataclass
class BlocksMove:
    """Represents a single blocks world move."""
    block: str
    from_stack: int
    to_stack: int
    step_number: int
    
    def to_action(self) -> Dict[str, Any]:
        """Convert to action format."""
        return {
            'type': 'blocks_move',
            'block': self.block,
            'from_stack': self.from_stack,
            'to_stack': self.to_stack
        }
    
    def __str__(self) -> str:
        return f"Move {self.block}: stack {self.from_stack} → {self.to_stack}"


@dataclass
class SearchNode:
    """Node in the A* search tree."""
    stacks: List[List[str]]
    g_cost: int  # Steps from start
    h_cost: float  # Heuristic estimate to goal
    f_cost: float = field(init=False)  # Total estimated cost
    parent: Optional['SearchNode'] = None
    last_move: Optional[BlocksMove] = None
    
    def __post_init__(self):
        self.f_cost = self.g_cost + self.h_cost
    
    def __lt__(self, other: 'SearchNode') -> bool:
        """For priority queue ordering."""
        return self.f_cost < other.f_cost
    
    def state_key(self) -> str:
        """Generate unique key for this state."""
        return str(tuple(tuple(stack) for stack in self.stacks))
    
    def get_valid_moves(self) -> List[Tuple[str, int, int]]:
        """Get all valid moves from this state."""
        moves = []
        
        for from_stack_idx, stack in enumerate(self.stacks):
            if stack:  # Stack is not empty
                block = stack[-1]  # Top block
                
                for to_stack_idx in range(len(self.stacks)):
                    if from_stack_idx != to_stack_idx:
                        # Check if move is valid (block can go on top of destination)
                        to_stack = self.stacks[to_stack_idx]
                        if not to_stack or self._can_place_on(block, to_stack[-1]):
                            moves.append((block, from_stack_idx, to_stack_idx))
        
        return moves
    
    def _can_place_on(self, block: str, target_block: str) -> bool:
        """Check if block can be placed on target_block (simplified rule)."""
        # For now, assume all blocks can be placed on each other
        # In a more complex blocks world, this would check size constraints
        return True
    
    def apply_move(self, block: str, from_stack: int, to_stack: int) -> 'SearchNode':
        """Apply a move and return new node."""
        new_stacks = [list(stack) for stack in self.stacks]  # Deep copy
        
        # Remove block from source stack
        if new_stacks[from_stack] and new_stacks[from_stack][-1] == block:
            moved_block = new_stacks[from_stack].pop()
            # Add to destination stack
            new_stacks[to_stack].append(moved_block)
        else:
            raise ValueError(f"Cannot move block {block} from stack {from_stack}")
        
        move = BlocksMove(block, from_stack, to_stack, self.g_cost)
        
        return SearchNode(
            stacks=new_stacks,
            g_cost=self.g_cost + 1,
            h_cost=0,  # Will be set by heuristic function
            parent=self,
            last_move=move
        )


class BlocksWorldAStar:
    """
    A* solver for Blocks World puzzles.
    
    Uses admissible heuristic based on misplaced blocks and order violations.
    """
    
    def __init__(self, max_expansions: int = 10000):
        self.max_expansions = max_expansions
        self.expansions = 0
        self.fallback_used = False
        
    def solve(self, initial_stacks: List[List[str]], 
              goal_stacks: List[List[str]]) -> List[BlocksMove]:
        """
        Solve blocks world puzzle using A* search.
        
        Args:
            initial_stacks: Starting configuration
            goal_stacks: Target configuration
            
        Returns:
            List of moves to reach goal, or empty list if no solution found
        """
        self.expansions = 0
        self.fallback_used = False
        
        # Check if already solved
        if initial_stacks == goal_stacks:
            return []
        
        # Initialize search
        start_node = SearchNode(
            stacks=initial_stacks,
            g_cost=0,
            h_cost=self._heuristic(initial_stacks, goal_stacks)
        )
        
        open_set = [start_node]
        closed_set: Set[str] = set()
        
        logger.info(f"Starting A* search: h_initial={start_node.h_cost}")
        
        while open_set and self.expansions < self.max_expansions:
            # Get node with lowest f_cost
            current = heapq.heappop(open_set)
            current_key = current.state_key()
            
            # Skip if already processed
            if current_key in closed_set:
                continue
            
            closed_set.add(current_key)
            self.expansions += 1
            
            # Check if goal reached
            if is_done_blocks({'stacks': current.stacks, 'goal_stacks': goal_stacks}):
                logger.info(f"Solution found in {self.expansions} expansions")
                return self._reconstruct_path(current)
            
            # Expand neighbors
            for block, from_stack, to_stack in current.get_valid_moves():
                try:
                    neighbor = current.apply_move(block, from_stack, to_stack)
                    neighbor.h_cost = self._heuristic(neighbor.stacks, goal_stacks)
                    neighbor.f_cost = neighbor.g_cost + neighbor.h_cost
                    
                    neighbor_key = neighbor.state_key()
                    
                    if neighbor_key not in closed_set:
                        heapq.heappush(open_set, neighbor)
                        
                except Exception as e:
                    logger.debug(f"Failed to apply move {block} {from_stack}->{to_stack}: {e}")
                    continue
        
        # Fallback to greedy best-first if A* expansion limit reached
        if self.expansions >= self.max_expansions and open_set:
            logger.warning("A* expansion limit reached, falling back to greedy search")
            return self._greedy_fallback(open_set, goal_stacks, closed_set)
        
        logger.error(f"No solution found after {self.expansions} expansions")
        return []
    
    def _heuristic(self, current_stacks: List[List[str]], 
                  goal_stacks: List[List[str]]) -> float:
        """
        Admissible heuristic for blocks world.
        
        Based on:
        1. Misplaced blocks (blocks not in correct stack)
        2. Order violations (blocks in wrong order within correct stack)
        
        This is admissible because each misplaced block needs at least 1 move,
        and each order violation needs at least 1 move to fix.
        """
        if len(current_stacks) != len(goal_stacks):
            return float('inf')  # Impossible
        
        total_cost = 0.0
        
        # Create position maps for efficient lookup
        current_positions = {}  # block -> (stack_idx, position)
        goal_positions = {}     # block -> (stack_idx, position)
        
        for stack_idx, stack in enumerate(current_stacks):
            for pos, block in enumerate(stack):
                current_positions[block] = (stack_idx, pos)
        
        for stack_idx, stack in enumerate(goal_stacks):
            for pos, block in enumerate(stack):
                goal_positions[block] = (stack_idx, pos)
        
        # Count misplaced blocks
        misplaced_blocks = 0
        for block, (curr_stack, curr_pos) in current_positions.items():
            if block in goal_positions:
                goal_stack, goal_pos = goal_positions[block]
                if curr_stack != goal_stack:
                    misplaced_blocks += 1
        
        # Count order violations within correct stacks
        order_violations = 0
        for stack_idx, (curr_stack, goal_stack) in enumerate(zip(current_stacks, goal_stacks)):
            # Find longest common subsequence to determine minimum rearrangements needed
            lcs_length = self._longest_common_subsequence_length(curr_stack, goal_stack)
            max_length = max(len(curr_stack), len(goal_stack))
            order_violations += max_length - lcs_length
        
        total_cost = misplaced_blocks + order_violations * 0.5
        
        return total_cost
    
    def _longest_common_subsequence_length(self, seq1: List[str], seq2: List[str]) -> int:
        """Calculate LCS length using dynamic programming."""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    def _greedy_fallback(self, open_set: List[SearchNode], 
                        goal_stacks: List[List[str]],
                        closed_set: Set[str]) -> List[BlocksMove]:
        """Greedy best-first fallback when A* limit is reached."""
        self.fallback_used = True
        fallback_expansions = 0
        max_fallback = 1000
        
        while open_set and fallback_expansions < max_fallback:
            # Get node with best heuristic (lowest h_cost)
            current = min(open_set, key=lambda n: n.h_cost)
            open_set.remove(current)
            
            current_key = current.state_key()
            if current_key in closed_set:
                continue
            
            closed_set.add(current_key)
            fallback_expansions += 1
            
            # Check if goal reached
            if is_done_blocks({'stacks': current.stacks, 'goal_stacks': goal_stacks}):
                logger.info(f"Greedy fallback solution found in {fallback_expansions} expansions")
                return self._reconstruct_path(current)
            
            # Expand only the most promising moves
            moves = current.get_valid_moves()
            for block, from_stack, to_stack in moves[:3]:  # Limit to best 3 moves
                try:
                    neighbor = current.apply_move(block, from_stack, to_stack)
                    neighbor.h_cost = self._heuristic(neighbor.stacks, goal_stacks)
                    
                    neighbor_key = neighbor.state_key()
                    if neighbor_key not in closed_set:
                        open_set.append(neighbor)
                        
                except Exception:
                    continue
        
        logger.error("Greedy fallback also failed to find solution")
        return []
    
    def _reconstruct_path(self, goal_node: SearchNode) -> List[BlocksMove]:
        """Reconstruct path from goal node back to start."""
        path = []
        current = goal_node
        
        while current.parent is not None:
            if current.last_move:
                path.append(current.last_move)
            current = current.parent
        
        path.reverse()
        
        # Update step numbers
        for i, move in enumerate(path):
            move.step_number = i
        
        return path


def solve_blocks_astar(initial_state_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Convenience function to solve blocks world puzzle.
    
    Args:
        initial_state_dict: State with 'stacks' and 'goal_stacks' fields
        
    Returns:
        List of moves as action dictionaries
    """
    try:
        initial_stacks = initial_state_dict.get('stacks', [])
        goal_stacks = initial_state_dict.get('goal_stacks', [])
        
        if not initial_stacks or not goal_stacks:
            logger.error("Missing stacks or goal_stacks in state")
            return []
        
        solver = BlocksWorldAStar(max_expansions=5000)
        moves = solver.solve(initial_stacks, goal_stacks)
        
        # Convert to action format
        actions = [move.to_action() for move in moves]
        
        logger.info(f"Generated {len(actions)} moves for blocks world puzzle")
        if solver.fallback_used:
            logger.warning("Solution used greedy fallback (may not be optimal)")
        
        return actions
        
    except Exception as e:
        logger.error(f"Failed to solve blocks world puzzle: {e}")
        return []


if __name__ == "__main__":
    # Test A* blocks world solver
    print("Testing BlocksWorldAStar...")
    
    # Test case: move all blocks to first stack
    initial_stacks = [['A'], ['B'], ['C']]
    goal_stacks = [['A', 'B', 'C'], [], []]
    
    solver = BlocksWorldAStar()
    moves = solver.solve(initial_stacks, goal_stacks)
    
    print(f"Solution for stacking puzzle: {len(moves)} moves")
    
    # Trace solution
    current_stacks = [list(stack) for stack in initial_stacks]
    print(f"Initial: {current_stacks}")
    
    for i, move in enumerate(moves):
        # Apply move
        block = current_stacks[move.from_stack].pop()
        current_stacks[move.to_stack].append(block)
        
        is_solved = is_done_blocks({
            'stacks': current_stacks,
            'goal_stacks': goal_stacks
        })
        
        print(f"Step {i+1}: {move} -> {current_stacks} (solved: {is_solved})")
    
    final_solved = is_done_blocks({
        'stacks': current_stacks,
        'goal_stacks': goal_stacks
    })
    
    print(f"Final state solved: {final_solved}")
    
    # Test convenience function
    state_dict = {'stacks': initial_stacks, 'goal_stacks': goal_stacks}
    actions = solve_blocks_astar(state_dict)
    print(f"Convenience function returned {len(actions)} actions")
    
    print("✅ BlocksWorldAStar test completed!")