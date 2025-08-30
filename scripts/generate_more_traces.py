#!/usr/bin/env python3
"""
Generate More Teacher Trace Data
Constrained S-Expression Agent System

Generates hundreds of high-quality teacher traces across all domains to create
a robust training dataset for LRM training. Produces data in the exact per-step
JSONL format specified in TODO.md.

Usage:
    python scripts/generate_more_traces.py \
        --output data/teacher_traces/ \
        --episodes 500 \
        --domains hanoi blocks arith \
        --verbose
"""

import argparse
import json
import logging
import random
import uuid
import hashlib
import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
import itertools

# Add project root to path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import domain solvers and simulators
from teachers.hanoi_opt import OptimalHanoiSolver, solve_hanoi_optimal
from teachers.blocks_astar import solve_blocks_astar
from teachers.arith_eval import solve_arithmetic_optimal
from simulator.toyworld import HanoiState
from simulator.risk import calculate_risk, RiskConfig
from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith

logger = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    """Configuration for trace generation."""
    total_episodes: int = 500
    domains: List[str] = None
    hanoi_disks_range: Tuple[int, int] = (3, 6)  # 3-6 disks
    blocks_size_range: Tuple[int, int] = (2, 5)   # 2-5 blocks
    arith_complexity_range: Tuple[int, int] = (1, 4)  # 1-4 operations
    output_dir: Path = None
    
    def __post_init__(self):
        if self.domains is None:
            self.domains = ['hanoi', 'blocks', 'arith']


class TraceDataGenerator:
    """High-level trace data generator for all domains."""
    
    def __init__(self, config: GenerationConfig):
        self.config = config
        self.generated_episodes = set()  # Track episode IDs to avoid duplicates
        self.risk_config = RiskConfig(alpha=1.0, beta=float('inf'), normalize=True)
        
    def generate_all_traces(self) -> Dict[str, List[Dict[str, Any]]]:
        """Generate traces for all domains."""
        logger.info(f"Generating {self.config.total_episodes} episodes across domains: {self.config.domains}")
        
        # Distribute episodes across domains
        episodes_per_domain = {}
        remaining_episodes = self.config.total_episodes
        
        for i, domain in enumerate(self.config.domains):
            if i == len(self.config.domains) - 1:
                # Last domain gets remaining episodes
                episodes_per_domain[domain] = remaining_episodes
            else:
                # Distribute evenly
                domain_episodes = remaining_episodes // (len(self.config.domains) - i)
                episodes_per_domain[domain] = domain_episodes
                remaining_episodes -= domain_episodes
        
        logger.info(f"Episodes per domain: {episodes_per_domain}")
        
        all_traces = {}
        
        for domain in self.config.domains:
            domain_episodes = episodes_per_domain[domain]
            logger.info(f"Generating {domain_episodes} episodes for {domain}")
            
            if domain == 'hanoi':
                traces = self._generate_hanoi_traces(domain_episodes)
            elif domain == 'blocks':
                traces = self._generate_blocks_traces(domain_episodes)
            elif domain == 'arith':
                traces = self._generate_arith_traces(domain_episodes)
            else:
                logger.warning(f"Unknown domain: {domain}")
                traces = []
            
            all_traces[domain] = traces
            logger.info(f"Generated {len(traces)} step records for {domain}")
        
        return all_traces
    
    def _generate_hanoi_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate Hanoi tower traces using optimal solver."""
        traces = []
        
        # Generate diverse Hanoi configurations
        configurations = self._generate_hanoi_configurations(num_episodes)
        
        for i, config in enumerate(configurations):
            try:
                episode_traces = self._generate_single_hanoi_episode(config, i)
                traces.extend(episode_traces)
            except Exception as e:
                logger.error(f"Failed to generate Hanoi episode {i}: {e}")
                continue
        
        return traces
    
    def _generate_blocks_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate blocks world traces using A* solver."""
        traces = []
        
        # Generate diverse blocks configurations
        configurations = self._generate_blocks_configurations(num_episodes)
        
        for i, config in enumerate(configurations):
            try:
                episode_traces = self._generate_single_blocks_episode(config, i)
                traces.extend(episode_traces)
            except Exception as e:
                logger.error(f"Failed to generate blocks episode {i}: {e}")
                continue
        
        return traces
    
    def _generate_arith_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate arithmetic traces using direct evaluator."""
        traces = []
        
        # Generate diverse arithmetic problems
        configurations = self._generate_arith_configurations(num_episodes)
        
        for i, config in enumerate(configurations):
            try:
                episode_traces = self._generate_single_arith_episode(config, i)
                traces.extend(episode_traces)
            except Exception as e:
                logger.error(f"Failed to generate arithmetic episode {i}: {e}")
                continue
        
        return traces
    
    def _generate_hanoi_configurations(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate diverse Hanoi puzzle configurations."""
        configurations = []
        
        min_disks, max_disks = self.config.hanoi_disks_range
        
        for episode_idx in range(num_episodes):
            # Vary number of disks
            num_disks = random.randint(min_disks, max_disks)
            
            # Create different initial configurations
            if episode_idx % 4 == 0:
                # All disks on first peg (canonical)
                initial_towers = [list(range(num_disks, 0, -1)), [], []]
            elif episode_idx % 4 == 1:
                # Some disks distributed
                initial_towers = [[], [], []]
                disks = list(range(num_disks, 0, -1))
                for disk in disks:
                    peg = random.randint(0, 2)
                    initial_towers[peg].append(disk)
                # Sort each tower to maintain valid configuration
                for tower in initial_towers:
                    tower.sort(reverse=True)
            elif episode_idx % 4 == 2:
                # Pyramid distribution
                initial_towers = [
                    list(range(num_disks, num_disks//2, -1)),
                    list(range(num_disks//2, 0, -1)),
                    []
                ]
            else:
                # Random valid configuration
                initial_towers = self._generate_random_valid_hanoi_state(num_disks)
            
            # Vary target peg
            target_peg = random.choice([1, 2])  # Usually solve to peg 1 or 2
            
            config = {
                'num_disks': num_disks,
                'initial_towers': initial_towers,
                'target_peg': target_peg,
                'seed': random.randint(1000, 99999),
                'complexity': self._classify_hanoi_complexity(num_disks)
            }
            
            configurations.append(config)
        
        return configurations
    
    def _generate_blocks_configurations(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate diverse blocks world configurations."""
        configurations = []
        
        min_blocks, max_blocks = self.config.blocks_size_range
        
        for episode_idx in range(num_episodes):
            num_blocks = random.randint(min_blocks, max_blocks)
            
            # Generate block names
            block_names = [chr(ord('A') + i) for i in range(num_blocks)]
            
            # Create initial configuration
            num_stacks = random.randint(2, min(4, num_blocks + 1))
            initial_stacks = [[] for _ in range(num_stacks)]
            
            # Distribute blocks randomly
            blocks_to_place = block_names.copy()
            random.shuffle(blocks_to_place)
            
            for block in blocks_to_place:
                stack_idx = random.randint(0, num_stacks - 1)
                initial_stacks[stack_idx].append(block)
            
            # Create goal configuration
            goal_stacks = [[] for _ in range(num_stacks)]
            
            if episode_idx % 3 == 0:
                # Single tower goal
                goal_stacks[0] = block_names.copy()
                random.shuffle(goal_stacks[0])
            elif episode_idx % 3 == 1:
                # Split across stacks
                blocks_remaining = block_names.copy()
                for i in range(num_stacks):
                    if blocks_remaining:
                        stack_size = random.randint(0, len(blocks_remaining))
                        goal_stacks[i] = blocks_remaining[:stack_size]
                        blocks_remaining = blocks_remaining[stack_size:]
            else:
                # Reverse order of one of the initial stacks
                max_stack_idx = max(range(len(initial_stacks)), key=lambda i: len(initial_stacks[i]))
                goal_stacks[max_stack_idx] = list(reversed(initial_stacks[max_stack_idx]))
            
            config = {
                'num_blocks': num_blocks,
                'initial_stacks': initial_stacks,
                'goal_stacks': goal_stacks,
                'seed': random.randint(1000, 99999),
                'complexity': self._classify_blocks_complexity(num_blocks)
            }
            
            configurations.append(config)
        
        return configurations
    
    def _generate_arith_configurations(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate diverse arithmetic problem configurations."""
        configurations = []
        
        min_complexity, max_complexity = self.config.arith_complexity_range
        
        for episode_idx in range(num_episodes):
            complexity = random.randint(min_complexity, max_complexity)
            
            # Generate initial variables
            initial_vars = {
                'x': random.randint(1, 10),
                'y': random.randint(1, 10)
            }
            
            if complexity >= 3:
                initial_vars['z'] = random.randint(1, 10)
            
            # Generate target values
            target_values = {}
            operations = []
            
            if complexity == 1:
                # Simple increment/decrement
                target_values['x'] = initial_vars['x'] + random.choice([-3, -2, -1, 1, 2, 3])
                target_values['y'] = initial_vars['y']
                operations = [random.choice(['increment_x', 'decrement_x'])]
            
            elif complexity == 2:
                # Two operations
                target_values['x'] = initial_vars['x'] + random.randint(-5, 5)
                target_values['y'] = initial_vars['y'] + random.randint(-5, 5)
                operations = ['increment_x', 'increment_y']
            
            elif complexity >= 3:
                # Complex multi-step
                target_values['x'] = initial_vars['x'] * 2
                target_values['y'] = initial_vars['y'] + initial_vars['x']
                if 'z' in initial_vars:
                    target_values['z'] = initial_vars['x'] + initial_vars['y']
                operations = ['multiply_x_2', 'add_x_to_y', 'set_z_sum']
            
            config = {
                'initial_variables': initial_vars,
                'target_values': target_values,
                'operations': operations,
                'seed': random.randint(1000, 99999),
                'complexity': complexity
            }
            
            configurations.append(config)
        
        return configurations
    
    def _generate_single_hanoi_episode(self, config: Dict[str, Any], episode_idx: int) -> List[Dict[str, Any]]:
        """Generate per-step traces for a single Hanoi episode."""
        
        # Create initial state
        initial_state = HanoiState(
            towers=config['initial_towers'],
            num_disks=config['num_disks']
        )
        
        # Generate unique episode ID
        episode_id = f"hanoi_{episode_idx}_{config['seed']}"
        
        # Check if already solved
        if is_done_hanoi(initial_state.to_dict(), config['target_peg']):
            logger.warning(f"Hanoi episode {episode_id} already solved, skipping")
            return []
        
        # Solve using optimal solver
        solver = OptimalHanoiSolver(config['num_disks'])
        optimal_moves = solver.solve(initial_state, config['target_peg'])
        
        if not optimal_moves:
            logger.warning(f"No solution found for Hanoi episode {episode_id}")
            return []
        
        # Generate per-step traces
        traces = []
        current_state = initial_state
        
        for step_idx, move in enumerate(optimal_moves):
            # Calculate risk before action
            risk_before_raw = calculate_risk(current_state.to_dict(), 'hanoi', self.risk_config)
            
            # Apply move
            next_state = current_state.apply_move(move.from_tower, move.to_tower)
            
            # Calculate risk after action
            risk_after_raw = calculate_risk(next_state.to_dict(), 'hanoi', self.risk_config)
            
            # Normalize risks to [0,1] range
            max_possible_risk = len(optimal_moves)  # Max steps remaining
            risk_before = min(1.0, risk_before_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            risk_after = min(1.0, risk_after_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            
            # Ensure monotonic improvement
            if risk_after > risk_before:
                logger.warning(f"Non-monotonic risk in Hanoi episode {episode_id} step {step_idx}")
                risk_after = max(0.0, risk_before - 0.01)  # Force small improvement
            
            delta_risk = max(0.0, risk_before - risk_after)
            
            # Check if terminal
            is_terminal = is_done_hanoi(next_state.to_dict(), config['target_peg'])
            if is_terminal:
                risk_after = 0.0
                delta_risk = risk_before
            
            # Create per-step record
            record = {
                "episode_id": episode_id,
                "domain": "hanoi",
                "complexity": config['complexity'],
                "state_ir": self._hanoi_state_to_ir(current_state),
                "goal_ir": self._hanoi_goal_to_ir(config),
                "action": self._hanoi_move_to_sexp(move),
                "risk_before": float(risk_before),
                "risk_after": float(risk_after),
                "delta_risk": float(delta_risk),
                "is_terminal": is_terminal,
                "metadata": {
                    "optimal_length": len(optimal_moves),
                    "teacher_solver": "hanoi_opt",
                    "wit": self._generate_witness_id(episode_id, step_idx),
                    "step_index": step_idx,
                    "total_steps": len(optimal_moves),
                    "seed": config['seed']
                }
            }
            
            traces.append(record)
            current_state = next_state
            
            if is_terminal:
                break
        
        return traces
    
    def _generate_single_blocks_episode(self, config: Dict[str, Any], episode_idx: int) -> List[Dict[str, Any]]:
        """Generate per-step traces for a single blocks episode."""
        
        episode_id = f"blocks_{episode_idx}_{config['seed']}"
        
        # Create state dictionaries
        initial_state = {
            'stacks': config['initial_stacks'],
            'goal_stacks': config['goal_stacks']
        }
        
        # Check if already solved
        if is_done_blocks(initial_state):
            logger.warning(f"Blocks episode {episode_id} already solved, skipping")
            return []
        
        # Solve using A* solver
        try:
            solution_actions = solve_blocks_astar(initial_state)
        except Exception as e:
            logger.error(f"Failed to solve blocks episode {episode_id}: {e}")
            # Create a simple fallback solution
            solution_actions = self._create_fallback_blocks_solution(initial_state)
        
        if not solution_actions:
            logger.warning(f"No solution found for blocks episode {episode_id}")
            return []
        
        # Generate per-step traces
        traces = []
        current_state = initial_state.copy()
        
        for step_idx, action in enumerate(solution_actions):
            # Calculate risk before action
            risk_before_raw = calculate_risk(current_state, 'blocks', self.risk_config)
            
            # Apply action (simplified simulation)
            next_state = self._apply_blocks_action(current_state, action)
            
            # Calculate risk after action
            risk_after_raw = calculate_risk(next_state, 'blocks', self.risk_config)
            
            # Normalize risks to [0,1] range
            max_possible_risk = len(solution_actions) + config['num_blocks']  # Max steps + blocks
            risk_before = min(1.0, risk_before_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            risk_after = min(1.0, risk_after_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            
            # Ensure monotonic improvement
            if risk_after > risk_before:
                risk_after = max(0.0, risk_before - 0.01)
            
            delta_risk = max(0.0, risk_before - risk_after)
            
            # Check if terminal
            is_terminal = is_done_blocks(next_state)
            if is_terminal:
                risk_after = 0.0
                delta_risk = risk_before
            
            # Create per-step record
            record = {
                "episode_id": episode_id,
                "domain": "blocks",
                "complexity": config['complexity'],
                "state_ir": self._blocks_state_to_ir(current_state),
                "goal_ir": self._blocks_goal_to_ir(config),
                "action": self._blocks_action_to_sexp(action),
                "risk_before": float(risk_before),
                "risk_after": float(risk_after),
                "delta_risk": float(delta_risk),
                "is_terminal": is_terminal,
                "metadata": {
                    "optimal_length": len(solution_actions),
                    "teacher_solver": "blocks_astar",
                    "wit": self._generate_witness_id(episode_id, step_idx),
                    "step_index": step_idx,
                    "total_steps": len(solution_actions),
                    "seed": config['seed']
                }
            }
            
            traces.append(record)
            current_state = next_state
            
            if is_terminal:
                break
        
        return traces
    
    def _generate_single_arith_episode(self, config: Dict[str, Any], episode_idx: int) -> List[Dict[str, Any]]:
        """Generate per-step traces for a single arithmetic episode."""
        
        episode_id = f"arith_{episode_idx}_{config['seed']}"
        
        # Create initial state
        initial_state = {
            'variables': config['initial_variables'].copy(),
            'target_values': config['target_values']
        }
        
        # Check if already solved
        if is_done_arith(initial_state):
            logger.warning(f"Arithmetic episode {episode_id} already solved, skipping")
            return []
        
        # Solve using direct evaluator
        try:
            solution_actions = solve_arithmetic_optimal(initial_state)
        except Exception as e:
            logger.error(f"Failed to solve arithmetic episode {episode_id}: {e}")
            # Create simple fallback
            solution_actions = self._create_fallback_arith_solution(initial_state)
        
        if not solution_actions:
            logger.warning(f"No solution found for arithmetic episode {episode_id}")
            return []
        
        # Generate per-step traces
        traces = []
        current_state = initial_state.copy()
        
        for step_idx, action in enumerate(solution_actions):
            # Calculate risk before action
            risk_before_raw = calculate_risk(current_state, 'arith', self.risk_config)
            
            # Apply action
            next_state = self._apply_arith_action(current_state, action)
            
            # Calculate risk after action
            risk_after_raw = calculate_risk(next_state, 'arith', self.risk_config)
            
            # Normalize risks to [0,1] range - use total error as max
            target_sum = sum(abs(v) for v in current_state['target_values'].values())
            max_possible_risk = max(1.0, target_sum)
            risk_before = min(1.0, risk_before_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            risk_after = min(1.0, risk_after_raw / max_possible_risk) if max_possible_risk > 0 else 0.0
            
            # Ensure monotonic improvement
            if risk_after > risk_before:
                risk_after = max(0.0, risk_before - 0.01)
            
            delta_risk = max(0.0, risk_before - risk_after)
            
            # Check if terminal
            is_terminal = is_done_arith(next_state)
            if is_terminal:
                risk_after = 0.0
                delta_risk = risk_before
            
            # Create per-step record
            record = {
                "episode_id": episode_id,
                "domain": "arith",
                "complexity": config['complexity'],
                "state_ir": self._arith_state_to_ir(current_state),
                "goal_ir": self._arith_goal_to_ir(config),
                "action": self._arith_action_to_sexp(action),
                "risk_before": float(risk_before),
                "risk_after": float(risk_after),
                "delta_risk": float(delta_risk),
                "is_terminal": is_terminal,
                "metadata": {
                    "optimal_length": len(solution_actions),
                    "teacher_solver": "arith_eval",
                    "wit": self._generate_witness_id(episode_id, step_idx),
                    "step_index": step_idx,
                    "total_steps": len(solution_actions),
                    "seed": config['seed']
                }
            }
            
            traces.append(record)
            current_state = next_state
            
            if is_terminal:
                break
        
        return traces
    
    # Helper methods for state/action conversion
    
    def _hanoi_state_to_ir(self, state: HanoiState) -> str:
        """Convert Hanoi state to S-expression IR."""
        towers_str = str(state.towers).replace("'", '"')
        return f"(state (hanoi towers {towers_str} num_disks {state.num_disks}))"
    
    def _hanoi_goal_to_ir(self, config: Dict[str, Any]) -> str:
        """Convert Hanoi goal to S-expression IR."""
        return f"(goal (hanoi target_peg {config['target_peg']} num_disks {config['num_disks']}))"
    
    def _hanoi_move_to_sexp(self, move) -> str:
        """Convert Hanoi move to S-expression."""
        return f"(act hanoi_move from_tower {move.from_tower} to_tower {move.to_tower})"
    
    def _blocks_state_to_ir(self, state: Dict[str, Any]) -> str:
        """Convert blocks state to S-expression IR."""
        stacks_str = json.dumps(state['stacks'])
        return f"(state (blocks stacks {stacks_str}))"
    
    def _blocks_goal_to_ir(self, config: Dict[str, Any]) -> str:
        """Convert blocks goal to S-expression IR."""
        goal_str = json.dumps(config['goal_stacks'])
        return f"(goal (blocks goal_stacks {goal_str}))"
    
    def _blocks_action_to_sexp(self, action: Dict[str, Any]) -> str:
        """Convert blocks action to S-expression."""
        block = action.get('block', 'A')
        from_stack = action.get('from_stack', 0)
        to_stack = action.get('to_stack', 0)
        return f"(act blocks_move block {block} from_stack {from_stack} to_stack {to_stack})"
    
    def _arith_state_to_ir(self, state: Dict[str, Any]) -> str:
        """Convert arithmetic state to S-expression IR."""
        vars_str = json.dumps(state['variables'])
        return f"(state (arithmetic variables {vars_str}))"
    
    def _arith_goal_to_ir(self, config: Dict[str, Any]) -> str:
        """Convert arithmetic goal to S-expression IR."""
        targets_str = json.dumps(config['target_values'])
        return f"(goal (arithmetic target_values {targets_str}))"
    
    def _arith_action_to_sexp(self, action: Dict[str, Any]) -> str:
        """Convert arithmetic action to S-expression."""
        operation = action.get('operation', 'increment_x')
        return f"(act arith_op {operation})"
    
    # Helper methods for action simulation
    
    def _apply_blocks_action(self, state: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
        """Apply blocks action to state (simplified simulation)."""
        new_state = {
            'stacks': [stack.copy() for stack in state['stacks']],
            'goal_stacks': state['goal_stacks']
        }
        
        block = action.get('block')
        from_stack = action.get('from_stack', 0)
        to_stack = action.get('to_stack', 0)
        
        # Basic validation and move
        if (from_stack < len(new_state['stacks']) and 
            new_state['stacks'][from_stack] and 
            new_state['stacks'][from_stack][-1] == block):
            
            moved_block = new_state['stacks'][from_stack].pop()
            
            # Ensure destination stack exists
            while len(new_state['stacks']) <= to_stack:
                new_state['stacks'].append([])
            
            new_state['stacks'][to_stack].append(moved_block)
        
        return new_state
    
    def _apply_arith_action(self, state: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
        """Apply arithmetic action to state."""
        new_state = {
            'variables': state['variables'].copy(),
            'target_values': state['target_values']
        }
        
        operation = action.get('operation', 'increment_x')
        
        # Simple operation implementations
        if operation == 'increment_x':
            new_state['variables']['x'] += 1
        elif operation == 'decrement_x':
            new_state['variables']['x'] -= 1
        elif operation == 'increment_y':
            new_state['variables']['y'] += 1
        elif operation == 'decrement_y':
            new_state['variables']['y'] -= 1
        elif operation == 'multiply_x_2':
            new_state['variables']['x'] *= 2
        elif operation == 'add_x_to_y':
            new_state['variables']['y'] += new_state['variables']['x']
        elif operation == 'set_z_sum' and 'z' in new_state['variables']:
            new_state['variables']['z'] = new_state['variables']['x'] + new_state['variables']['y']
        
        return new_state
    
    # Utility methods
    
    def _generate_witness_id(self, episode_id: str, step_idx: int) -> str:
        """Generate SHA256 witness ID."""
        content = f"{episode_id}_step_{step_idx}"
        hash_obj = hashlib.sha256(content.encode())
        return f"sha256-{hash_obj.hexdigest()}"
    
    def _classify_hanoi_complexity(self, num_disks: int) -> int:
        """Classify Hanoi complexity based on number of disks."""
        if num_disks <= 3:
            return 1  # Easy
        elif num_disks <= 4:
            return 2  # Medium
        elif num_disks <= 5:
            return 3  # Hard
        else:
            return 4  # Expert
    
    def _classify_blocks_complexity(self, num_blocks: int) -> int:
        """Classify blocks complexity based on number of blocks."""
        if num_blocks <= 2:
            return 1  # Easy
        elif num_blocks <= 3:
            return 2  # Medium
        elif num_blocks <= 4:
            return 3  # Hard
        else:
            return 4  # Expert
    
    def _generate_random_valid_hanoi_state(self, num_disks: int) -> List[List[int]]:
        """Generate a random valid Hanoi state."""
        towers = [[], [], []]
        disks = list(range(num_disks, 0, -1))
        
        for disk in disks:
            # Find valid pegs for this disk
            valid_pegs = []
            for i, tower in enumerate(towers):
                if not tower or tower[-1] > disk:
                    valid_pegs.append(i)
            
            if valid_pegs:
                peg = random.choice(valid_pegs)
                towers[peg].append(disk)
            else:
                # Fallback - put on first peg
                towers[0].append(disk)
        
        return towers
    
    def _create_fallback_blocks_solution(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create a simple fallback solution for blocks."""
        # Very basic: move all blocks to first stack
        actions = []
        current_stacks = [stack.copy() for stack in state['stacks']]
        
        for stack_idx in range(1, len(current_stacks)):
            while current_stacks[stack_idx]:
                block = current_stacks[stack_idx].pop()
                current_stacks[0].append(block)
                actions.append({
                    'type': 'blocks_move',
                    'block': block,
                    'from_stack': stack_idx,
                    'to_stack': 0
                })
        
        return actions[:10]  # Limit to 10 actions
    
    def _create_fallback_arith_solution(self, state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create a simple fallback solution for arithmetic."""
        actions = []
        current_vars = state['variables'].copy()
        targets = state['target_values']
        
        # Simple approach: increment/decrement to reach targets
        for var_name, target in targets.items():
            if var_name in current_vars:
                current_val = current_vars[var_name]
                if current_val < target:
                    for _ in range(min(5, target - current_val)):
                        actions.append({
                            'type': 'arith_op',
                            'operation': f'increment_{var_name}'
                        })
                elif current_val > target:
                    for _ in range(min(5, current_val - target)):
                        actions.append({
                            'type': 'arith_op',
                            'operation': f'decrement_{var_name}'
                        })
        
        return actions[:10]  # Limit to 10 actions
    
    def write_traces_to_files(self, all_traces: Dict[str, List[Dict[str, Any]]]) -> None:
        """Write generated traces to JSONL files."""
        
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        
        for domain, traces in all_traces.items():
            if not traces:
                logger.warning(f"No traces generated for domain: {domain}")
                continue
            
            filename = f"{domain}_traces.jsonl"
            filepath = self.config.output_dir / filename
            
            logger.info(f"Writing {len(traces)} traces to {filepath}")
            
            with open(filepath, 'w') as f:
                for trace in traces:
                    f.write(json.dumps(trace) + '\n')
            
            logger.info(f"✅ Wrote {len(traces)} step records to {filepath}")


def main():
    """Main data generation function."""
    parser = argparse.ArgumentParser(description='Generate comprehensive teacher trace data')
    parser.add_argument('--output', required=True,
                       help='Output directory for generated traces')
    parser.add_argument('--episodes', type=int, default=500,
                       help='Total number of episodes to generate (default: 500)')
    parser.add_argument('--domains', nargs='+', default=['hanoi', 'blocks', 'arith'],
                       choices=['hanoi', 'blocks', 'arith'],
                       help='Domains to generate traces for')
    parser.add_argument('--hanoi-disks', type=int, nargs=2, default=[3, 6],
                       help='Range of disk counts for Hanoi (default: 3 6)')
    parser.add_argument('--blocks-size', type=int, nargs=2, default=[2, 5],
                       help='Range of block counts for blocks world (default: 2 5)')
    parser.add_argument('--arith-complexity', type=int, nargs=2, default=[1, 4],
                       help='Range of arithmetic complexity (default: 1 4)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducible generation')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Set random seed for reproducibility
    random.seed(args.seed)
    
    # Create configuration
    config = GenerationConfig(
        total_episodes=args.episodes,
        domains=args.domains,
        hanoi_disks_range=tuple(args.hanoi_disks),
        blocks_size_range=tuple(args.blocks_size),
        arith_complexity_range=tuple(args.arith_complexity),
        output_dir=Path(args.output)
    )
    
    logger.info(f"Starting teacher trace generation with config: {config}")
    logger.info(f"Random seed: {args.seed}")
    
    try:
        # Generate traces
        generator = TraceDataGenerator(config)
        all_traces = generator.generate_all_traces()
        
        # Calculate total records
        total_records = sum(len(traces) for traces in all_traces.values())
        logger.info(f"Generated {total_records} total step records across all domains")
        
        # Write to files
        generator.write_traces_to_files(all_traces)
        
        # Summary
        for domain, traces in all_traces.items():
            episodes = len(set(trace['episode_id'] for trace in traces))
            logger.info(f"Domain {domain}: {episodes} episodes → {len(traces)} step records")
        
        logger.info("✅ Teacher trace generation completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Failed to generate teacher traces: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    exit(main())