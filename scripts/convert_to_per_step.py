#!/usr/bin/env python3
"""
Convert Episode-Format Teacher Traces to Per-Step Format

Converts the existing episode-format teacher traces to the per-step format
required by the TODO.md specification.

Usage:
    python scripts/convert_to_per_step.py \
        --input data/teacher_traces/ \
        --output data/teacher_traces_per_step/
"""

import argparse
import json
import hashlib
import logging
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


def generate_wit(episode_id: str, step_index: int) -> str:
    """Generate SHA256 witness ID for a step."""
    content = f"{episode_id}_step_{step_index}"
    hash_obj = hashlib.sha256(content.encode())
    return f"sha256-{hash_obj.hexdigest()}"


def action_to_sexp(action: Dict[str, Any]) -> str:
    """Convert action dictionary to S-expression format."""
    action_type = action.get('type')
    
    if action_type == 'hanoi_move':
        from_tower = action['from_tower']
        to_tower = action['to_tower']
        return f"(act hanoi_move from_tower {from_tower} to_tower {to_tower})"
    
    elif action_type == 'arithmetic_op':
        operation = action['operation']
        return f"(act arith_op {operation})"
    
    elif action_type == 'blocks_move':
        # Handle blocks move action
        block = action.get('block', 'A')
        from_stack = action.get('from_stack', 0)
        to_stack = action.get('to_stack', 0)
        return f"(act blocks_move block {block} from_stack {from_stack} to_stack {to_stack})"
    
    else:
        # Fallback generic representation
        return f"(act {action_type} {json.dumps(action)})"


def state_to_ir(state: Dict[str, Any], domain: str) -> str:
    """Convert state dictionary to IR S-expression format."""
    
    if domain == 'hanoi':
        towers = state.get('towers', [])
        num_disks = state.get('num_disks', len([disk for tower in towers for disk in tower]))
        return f"(state (hanoi towers {towers} num_disks {num_disks}))"
    
    elif domain == 'blocks':
        # Handle blocks state representation
        stacks = state.get('stacks', [])
        return f"(state (blocks stacks {stacks}))"
    
    elif domain == 'arith':
        variables = state.get('variables', {})
        return f"(state (arithmetic variables {json.dumps(variables)}))"
    
    else:
        return f"(state {json.dumps(state)})"


def create_goal_ir(episode_data: Dict[str, Any], domain: str) -> str:
    """Create goal IR from episode data."""
    
    if domain == 'hanoi':
        target_peg = episode_data.get('target_peg', 2)
        num_disks = episode_data.get('initial_state', {}).get('num_disks', 3)
        return f"(goal (hanoi target_peg {target_peg} num_disks {num_disks}))"
    
    elif domain == 'blocks':
        # Simplified goal representation
        return f"(goal (blocks target_configuration final))"
    
    elif domain == 'arith':
        # Simplified arithmetic goal
        return f"(goal (arithmetic target_achieved true))"
    
    else:
        return f"(goal {domain} target achieved)"


def simulate_state_progression(episode_data: Dict[str, Any], domain: str) -> List[Dict[str, Any]]:
    """
    Simulate state progression for an episode to generate per-step states.
    
    This is a simplified simulation - in a real system, we would have
    the actual simulator to generate intermediate states.
    """
    initial_state = episode_data.get('initial_state', {})
    actions = episode_data.get('actions', [])
    
    # Handle different state formats by domain
    if domain == 'hanoi':
        current_state = initial_state.copy() if isinstance(initial_state, dict) else {'towers': initial_state}
    elif domain == 'blocks':
        current_state = {'stacks': initial_state} if isinstance(initial_state, list) else initial_state
    elif domain == 'arith':
        current_state = initial_state.copy() if isinstance(initial_state, dict) else {'variables': initial_state}
    else:
        current_state = initial_state.copy() if isinstance(initial_state, dict) else {'state': initial_state}
    
    # For this conversion, we'll create simplified state progressions
    states = []
    
    # Add initial state
    states.append(current_state.copy())
    
    # Simulate each action (simplified)
    for i, action in enumerate(actions):
        if domain == 'hanoi' and action.get('type') == 'hanoi_move':
            # Simulate hanoi move
            from_tower = action['from_tower']
            to_tower = action['to_tower']
            
            if ('towers' in current_state and 
                from_tower < len(current_state['towers']) and 
                current_state['towers'][from_tower]):
                # Move disk from source to destination
                disk = current_state['towers'][from_tower].pop()
                if to_tower >= len(current_state['towers']):
                    # Extend towers list if needed
                    while len(current_state['towers']) <= to_tower:
                        current_state['towers'].append([])
                current_state['towers'][to_tower].append(disk)
        
        elif domain == 'blocks' and action.get('type') == 'blocks_move':
            # Simulate blocks move
            block = action.get('block')
            from_stack = action.get('from_stack', 0)
            to_stack = action.get('to_stack', 0)
            
            if ('stacks' in current_state and 
                from_stack < len(current_state['stacks']) and 
                current_state['stacks'][from_stack] and
                current_state['stacks'][from_stack][-1] == block):
                # Move block from source to destination stack
                moved_block = current_state['stacks'][from_stack].pop()
                if to_stack >= len(current_state['stacks']):
                    # Extend stacks list if needed
                    while len(current_state['stacks']) <= to_stack:
                        current_state['stacks'].append([])
                current_state['stacks'][to_stack].append(moved_block)
        
        # For other domains, we'll just keep the state the same for simplicity
        states.append(current_state.copy())
    
    return states


def convert_episode_to_steps(episode_data: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert a single episode to per-step records."""
    
    episode_id = episode_data['episode_id']
    domain = episode_data['domain']
    actions = episode_data.get('actions', [])
    risk_trace = episode_data.get('risk_trace', [])
    optimal_length = episode_data.get('optimal_length', len(actions))
    metadata = episode_data.get('metadata', {})
    
    # Ensure risk trace has enough values
    while len(risk_trace) <= len(actions):
        risk_trace.append(0.0)
    
    # Simulate state progression
    states = simulate_state_progression(episode_data, domain)
    
    # Create goal IR
    goal_ir = create_goal_ir(episode_data, domain)
    
    # Determine teacher solver based on domain
    teacher_solver_map = {
        'hanoi': 'hanoi_opt',
        'blocks': 'blocks_astar', 
        'arith': 'arith_eval'
    }
    teacher_solver = teacher_solver_map.get(domain, 'unknown')
    
    per_step_records = []
    
    for step_idx, action in enumerate(actions):
        # Get risk values and normalize to [0,1]
        risk_before_raw = risk_trace[step_idx] if step_idx < len(risk_trace) else 1.0
        risk_after_raw = risk_trace[step_idx + 1] if (step_idx + 1) < len(risk_trace) else 0.0
        
        # Normalize risk values to [0,1] range
        max_risk = max(risk_trace) if risk_trace else 1.0
        min_risk = min(risk_trace) if risk_trace else 0.0
        risk_range = max_risk - min_risk
        
        if risk_range > 0:
            risk_before = (risk_before_raw - min_risk) / risk_range
            risk_after = (risk_after_raw - min_risk) / risk_range
        else:
            risk_before = 1.0 if step_idx == 0 else 0.0
            risk_after = 0.0
        
        # Ensure risk_before >= risk_after (monotonic improvement)
        if risk_before < risk_after:
            risk_before, risk_after = risk_after, risk_before
        
        delta_risk = max(0.0, risk_before - risk_after)  # Ensure non-negative
        
        # Get states
        state_before = states[step_idx] if step_idx < len(states) else states[-1]
        
        # Check if this is terminal step
        is_terminal = (step_idx == len(actions) - 1) and (risk_after == 0.0)
        
        # Convert to per-step record
        record = {
            "episode_id": episode_id,
            "domain": domain,
            "complexity": 1,  # Simplified
            "state_ir": state_to_ir(state_before, domain),
            "goal_ir": goal_ir,
            "action": action_to_sexp(action),
            "risk_before": risk_before,
            "risk_after": risk_after,
            "delta_risk": delta_risk,
            "is_terminal": is_terminal,
            "metadata": {
                "optimal_length": optimal_length,
                "teacher_solver": teacher_solver,
                "wit": generate_wit(episode_id, step_idx),
                "step_index": step_idx,
                "total_steps": len(actions),
                "seed": metadata.get('seed', 12345)
            }
        }
        
        per_step_records.append(record)
    
    return per_step_records


def convert_file(input_path: Path, output_path: Path):
    """Convert a single JSONL file from episode to per-step format."""
    
    logger.info(f"Converting {input_path} -> {output_path}")
    
    # Ensure output directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    total_episodes = 0
    total_steps = 0
    
    with open(input_path, 'r') as infile, open(output_path, 'w') as outfile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            
            try:
                episode_data = json.loads(line)
                per_step_records = convert_episode_to_steps(episode_data)
                
                # Write each step record
                for record in per_step_records:
                    outfile.write(json.dumps(record) + '\n')
                
                total_episodes += 1
                total_steps += len(per_step_records)
                
            except json.JSONDecodeError as e:
                logger.warning(f"Invalid JSON in {input_path}: {e}")
                continue
            except Exception as e:
                logger.error(f"Error processing episode in {input_path}: {e}")
                continue
    
    logger.info(f"Converted {total_episodes} episodes -> {total_steps} steps")


def main():
    """Main conversion function."""
    parser = argparse.ArgumentParser(description='Convert episode traces to per-step format')
    parser.add_argument('--input', required=True, 
                       help='Input directory with episode-format JSONL files')
    parser.add_argument('--output', required=True,
                       help='Output directory for per-step format JSONL files')
    parser.add_argument('--verbose', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    input_dir = Path(args.input)
    output_dir = Path(args.output)
    
    if not input_dir.exists():
        logger.error(f"Input directory does not exist: {input_dir}")
        return 1
    
    logger.info(f"Converting teacher traces: {input_dir} -> {output_dir}")
    
    # Find all JSONL files in input directory
    jsonl_files = list(input_dir.glob('*.jsonl'))
    
    if not jsonl_files:
        logger.error(f"No JSONL files found in {input_dir}")
        return 1
    
    logger.info(f"Found {len(jsonl_files)} JSONL files to convert")
    
    # Convert each file
    for input_file in jsonl_files:
        output_file = output_dir / input_file.name
        
        try:
            convert_file(input_file, output_file)
        except Exception as e:
            logger.error(f"Failed to convert {input_file}: {e}")
            return 1
    
    logger.info("✅ Conversion completed successfully")
    return 0


if __name__ == '__main__':
    exit(main())