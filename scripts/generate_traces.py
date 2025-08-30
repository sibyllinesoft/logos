#!/usr/bin/env python3
"""
Teacher Trace Generation Script
Constrained S-Expression Agent System

Generates optimal traces from teacher solvers for LRM training.
"""

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Any, Tuple
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from simulator.toyworld import ToyWorld, HanoiState
from simulator.risk import calculate_risk
from teachers.hanoi_opt import solve_hanoi_optimal, OptimalHanoiSolver
from teachers.blocks_astar import solve_blocks_astar
from teachers.arith_eval import solve_arithmetic_optimal

logger = logging.getLogger(__name__)


class TeacherTraceGenerator:
    """Generates optimal teacher traces for all domains."""
    
    def __init__(self, seed: int = 12345):
        self.seed = seed
        self.rng = random.Random(seed)
        
        # Domain configurations
        self.hanoi_configs = [
            {'num_disks': 3, 'complexity': 'simple'},
            {'num_disks': 4, 'complexity': 'medium'}, 
            {'num_disks': 5, 'complexity': 'hard'},
        ]
        
        self.blocks_configs = [
            {'num_blocks': 3, 'num_stacks': 3, 'complexity': 'simple'},
            {'num_blocks': 4, 'num_stacks': 3, 'complexity': 'medium'},
            {'num_blocks': 5, 'num_stacks': 4, 'complexity': 'hard'},
        ]
        
        self.arith_configs = [
            {'num_vars': 2, 'max_target': 10, 'complexity': 'simple'},
            {'num_vars': 3, 'max_target': 50, 'complexity': 'medium'},
            {'num_vars': 4, 'max_target': 100, 'complexity': 'hard'},
        ]
        
    def generate_all_traces(self, num_episodes: int, output_dir: Path) -> Dict[str, int]:
        """Generate traces for all domains and save to files."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = {
            'hanoi_traces': 0,
            'blocks_traces': 0, 
            'arith_traces': 0,
            'total_steps': 0,
            'failed_episodes': 0
        }
        
        # Generate traces for each domain
        episodes_per_domain = num_episodes // 3
        
        logger.info(f"Generating {episodes_per_domain} episodes per domain...")
        
        # Hanoi traces
        hanoi_traces = self.generate_hanoi_traces(episodes_per_domain)
        hanoi_file = output_dir / "hanoi_traces.jsonl"
        self.save_traces(hanoi_traces, hanoi_file)
        stats['hanoi_traces'] = len(hanoi_traces)
        stats['total_steps'] += sum(len(trace['actions']) for trace in hanoi_traces)
        
        # Blocks traces
        blocks_traces = self.generate_blocks_traces(episodes_per_domain)
        blocks_file = output_dir / "blocks_traces.jsonl"
        self.save_traces(blocks_traces, blocks_file)
        stats['blocks_traces'] = len(blocks_traces)
        stats['total_steps'] += sum(len(trace['actions']) for trace in blocks_traces)
        
        # Arithmetic traces
        arith_traces = self.generate_arith_traces(episodes_per_domain)
        arith_file = output_dir / "arith_traces.jsonl"
        self.save_traces(arith_traces, arith_file)
        stats['arith_traces'] = len(arith_traces)
        stats['total_steps'] += sum(len(trace['actions']) for trace in arith_traces)
        
        logger.info(f"Generated {stats['total_steps']} total steps across all domains")
        return stats
    
    def generate_hanoi_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate optimal Hanoi traces."""
        traces = []
        
        for episode_id in range(num_episodes):
            try:
                # Pick random configuration
                config = self.rng.choice(self.hanoi_configs)
                num_disks = config['num_disks']
                
                # Create initial state (all disks on first peg)
                initial_towers = [list(range(num_disks, 0, -1)), [], []]
                initial_state = {
                    'towers': initial_towers,
                    'num_disks': num_disks
                }
                
                # Generate optimal solution
                actions = solve_hanoi_optimal(initial_state, target_peg=2)
                
                if not actions:
                    logger.warning(f"No solution found for Hanoi episode {episode_id}")
                    continue
                
                # Calculate risk at each step
                risk_trace = self._trace_risk_hanoi(initial_state, actions)
                
                trace = {
                    'episode_id': f"hanoi_{episode_id}",
                    'domain': 'hanoi',
                    'complexity': config['complexity'],
                    'initial_state': initial_state,
                    'target_peg': 2,
                    'actions': actions,
                    'risk_trace': risk_trace,
                    'optimal_length': len(actions),
                    'metadata': {
                        'seed': self.seed + episode_id,
                        'config': config,
                        'generated_at': time.time()
                    }
                }
                
                traces.append(trace)
                
            except Exception as e:
                logger.error(f"Failed to generate Hanoi episode {episode_id}: {e}")
                continue
        
        logger.info(f"Generated {len(traces)} Hanoi traces")
        return traces
    
    def generate_blocks_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate optimal Blocks World traces."""
        traces = []
        
        for episode_id in range(num_episodes):
            try:
                # Pick random configuration
                config = self.rng.choice(self.blocks_configs)
                num_blocks = config['num_blocks']
                num_stacks = config['num_stacks']
                
                # Generate random initial and goal configurations
                blocks = [chr(ord('A') + i) for i in range(num_blocks)]
                
                initial_stacks, goal_stacks = self._generate_blocks_problem(
                    blocks, num_stacks
                )
                
                state_dict = {
                    'stacks': initial_stacks,
                    'goal_stacks': goal_stacks
                }
                
                # Generate optimal solution
                actions = solve_blocks_astar(state_dict)
                
                if not actions:
                    logger.warning(f"No solution found for Blocks episode {episode_id}")
                    continue
                
                # Calculate risk at each step
                risk_trace = self._trace_risk_blocks(state_dict, actions)
                
                trace = {
                    'episode_id': f"blocks_{episode_id}",
                    'domain': 'blocks',
                    'complexity': config['complexity'],
                    'initial_state': initial_stacks,
                    'goal_state': goal_stacks,
                    'actions': actions,
                    'risk_trace': risk_trace,
                    'optimal_length': len(actions),
                    'metadata': {
                        'seed': self.seed + episode_id,
                        'config': config,
                        'generated_at': time.time()
                    }
                }
                
                traces.append(trace)
                
            except Exception as e:
                logger.error(f"Failed to generate Blocks episode {episode_id}: {e}")
                continue
        
        logger.info(f"Generated {len(traces)} Blocks traces")
        return traces
    
    def generate_arith_traces(self, num_episodes: int) -> List[Dict[str, Any]]:
        """Generate optimal Arithmetic traces."""
        traces = []
        
        for episode_id in range(num_episodes):
            try:
                # Pick random configuration
                config = self.rng.choice(self.arith_configs)
                num_vars = config['num_vars']
                max_target = config['max_target']
                
                # Generate random arithmetic problem
                var_names = [chr(ord('x') + i) for i in range(num_vars)]
                
                initial_vars = {
                    var: self.rng.uniform(1.0, 10.0) for var in var_names
                }
                
                target_vars = {
                    var: self.rng.uniform(1.0, max_target) for var in var_names
                }
                
                state_dict = {
                    'variables': initial_vars,
                    'target_values': target_vars
                }
                
                # Generate optimal solution
                actions = solve_arithmetic_optimal(state_dict)
                
                if not actions:
                    logger.warning(f"No solution found for Arith episode {episode_id}")
                    continue
                
                # Calculate risk at each step
                risk_trace = self._trace_risk_arith(state_dict, actions)
                
                trace = {
                    'episode_id': f"arith_{episode_id}",
                    'domain': 'arith',
                    'complexity': config['complexity'],
                    'initial_state': initial_vars,
                    'target_state': target_vars,
                    'actions': actions,
                    'risk_trace': risk_trace,
                    'optimal_length': len(actions),
                    'metadata': {
                        'seed': self.seed + episode_id,
                        'config': config,
                        'generated_at': time.time()
                    }
                }
                
                traces.append(trace)
                
            except Exception as e:
                logger.error(f"Failed to generate Arith episode {episode_id}: {e}")
                continue
        
        logger.info(f"Generated {len(traces)} Arithmetic traces")
        return traces
    
    def _generate_blocks_problem(self, blocks: List[str], num_stacks: int) -> Tuple[List[List[str]], List[List[str]]]:
        """Generate a solvable blocks world problem."""
        # Create initial configuration (blocks scattered)
        initial_stacks = [[] for _ in range(num_stacks)]
        for i, block in enumerate(blocks):
            stack_idx = i % num_stacks
            initial_stacks[stack_idx].append(block)
        
        # Create goal configuration (different from initial)
        goal_stacks = [[] for _ in range(num_stacks)]
        
        # Put all blocks in first stack for simplicity
        goal_stacks[0] = blocks[:]
        
        return initial_stacks, goal_stacks
    
    def _trace_risk_hanoi(self, initial_state: Dict[str, Any], actions: List[Dict[str, Any]]) -> List[float]:
        """Trace risk values through Hanoi solution."""
        risk_trace = []
        current_state = HanoiState.from_dict(initial_state)
        
        # Initial risk
        risk = calculate_risk(initial_state, 'hanoi')
        risk_trace.append(risk)
        
        # Risk after each action
        for action in actions:
            current_state = current_state.apply_move(action['from_tower'], action['to_tower'])
            risk = calculate_risk(current_state.to_dict(), 'hanoi')
            risk_trace.append(risk)
        
        return risk_trace
    
    def _trace_risk_blocks(self, state_dict: Dict[str, Any], actions: List[Dict[str, Any]]) -> List[float]:
        """Trace risk values through Blocks solution."""
        risk_trace = []
        current_stacks = [list(stack) for stack in state_dict['stacks']]
        goal_stacks = state_dict['goal_stacks']
        
        # Initial risk
        state = {'stacks': current_stacks, 'goal_stacks': goal_stacks}
        risk = calculate_risk(state, 'blocks')
        risk_trace.append(risk)
        
        # Risk after each action
        for action in actions:
            # Apply move
            block = action['block']
            from_stack = action['from_stack']
            to_stack = action['to_stack']
            
            # Find and move block
            if current_stacks[from_stack] and current_stacks[from_stack][-1] == block:
                moved_block = current_stacks[from_stack].pop()
                current_stacks[to_stack].append(moved_block)
            
            state = {'stacks': current_stacks, 'goal_stacks': goal_stacks}
            risk = calculate_risk(state, 'blocks')
            risk_trace.append(risk)
        
        return risk_trace
    
    def _trace_risk_arith(self, state_dict: Dict[str, Any], actions: List[Dict[str, Any]]) -> List[float]:
        """Trace risk values through Arithmetic solution."""
        risk_trace = []
        current_vars = state_dict['variables'].copy()
        target_vars = state_dict['target_values']
        
        # Initial risk  
        state = {'variables': current_vars, 'target_values': target_vars}
        risk = calculate_risk(state, 'arith')
        risk_trace.append(risk)
        
        # Risk after each action
        for action in actions:
            operation = action['operation']
            
            # Apply operation (simplified)
            try:
                if "=" in operation:
                    var_name, expr = operation.split("=", 1)
                    var_name = var_name.strip()
                    expr = expr.strip()
                    
                    # Replace variable names with values
                    eval_expr = expr
                    for var, val in current_vars.items():
                        eval_expr = eval_expr.replace(var, str(val))
                    
                    result = eval(eval_expr)
                    current_vars[var_name] = float(result)
                    
            except Exception as e:
                logger.warning(f"Failed to apply operation {operation}: {e}")
            
            state = {'variables': current_vars, 'target_values': target_vars}
            risk = calculate_risk(state, 'arith')
            risk_trace.append(risk)
        
        return risk_trace
    
    def save_traces(self, traces: List[Dict[str, Any]], output_file: Path):
        """Save traces to JSONL file."""
        with open(output_file, 'w') as f:
            for trace in traces:
                f.write(json.dumps(trace) + '\n')
        
        logger.info(f"Saved {len(traces)} traces to {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description='Generate teacher traces for LRM training')
    parser.add_argument('--num-episodes', type=int, default=30, 
                       help='Number of episodes to generate (default: 30)')
    parser.add_argument('--output-dir', type=Path, default='data/teacher_traces',
                       help='Output directory (default: data/teacher_traces)')
    parser.add_argument('--seed', type=int, default=12345,
                       help='Random seed (default: 12345)')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger.info(f"Starting teacher trace generation...")
    logger.info(f"  Episodes: {args.num_episodes}")
    logger.info(f"  Output: {args.output_dir}")
    logger.info(f"  Seed: {args.seed}")
    
    # Generate traces
    generator = TeacherTraceGenerator(seed=args.seed)
    start_time = time.time()
    
    try:
        stats = generator.generate_all_traces(args.num_episodes, args.output_dir)
        
        duration = time.time() - start_time
        logger.info(f"Generation completed in {duration:.2f} seconds")
        logger.info(f"Statistics: {stats}")
        
        print(f"✅ Successfully generated teacher traces:")
        print(f"   Hanoi: {stats['hanoi_traces']} episodes")
        print(f"   Blocks: {stats['blocks_traces']} episodes")  
        print(f"   Arithmetic: {stats['arith_traces']} episodes")
        print(f"   Total steps: {stats['total_steps']}")
        print(f"   Output: {args.output_dir}")
        
    except Exception as e:
        logger.error(f"Trace generation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())