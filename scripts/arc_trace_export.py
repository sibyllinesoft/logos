#!/usr/bin/env python3
"""
ARC Trace Export Script

Converts per-episode JSONL logs from ARC harness runs into the standardized
ARC trace format specified in docs/arc_trace_schema.md.

Usage:
    python scripts/arc_trace_export.py \
      --episodes artifacts/arc/run_2025-09-03.jsonl \
      --out traces/

Inputs: Per-episode JSONL from ARC harness logs or run-id pointing to telemetry
Output: traces/{task_id}_{seed}_{run_id}.json files in the schema format

Mapping (log → trace):
- Episode start → emit initGrid
- Hypothesis scoring → emit hypothesis(topK)
- VOI scoring → emit voi(bars)
- CRM ops → emit crm(expand/collapse, ref, reason) and memory(pressure, forced_expand_rate)
- Grid edits → emit gridPatch (sparse triplets)
- Each decision → emit safety(dominance_margin, ece_bin)
- Finalize → emit commit(grid, result)
"""

import argparse
import json
import hashlib
import logging
import time
import uuid
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

logger = logging.getLogger(__name__)


class ARCTraceExporter:
    """Exports ARC episode logs to standardized trace format."""
    
    def __init__(self):
        self.version = "arc-replay/1.0"
        self.default_palette = list(range(10))  # Standard ARC colors 0-9
        
    def export_traces(self, episodes_file: Path, output_dir: Path) -> Dict[str, Any]:
        """
        Export all episodes from JSONL file to trace format.
        
        Args:
            episodes_file: Path to JSONL file with episode data
            output_dir: Directory to write trace files
            
        Returns:
            Dictionary with export statistics
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        
        stats = {
            'episodes_processed': 0,
            'traces_exported': 0,
            'failed_exports': 0,
            'total_events': 0,
            'file_sizes': []
        }
        
        logger.info(f"Reading episodes from {episodes_file}")
        
        try:
            with open(episodes_file, 'r') as f:
                for line_num, line in enumerate(f, 1):
                    try:
                        episode_data = json.loads(line.strip())
                        stats['episodes_processed'] += 1
                        
                        trace_data = self.convert_episode_to_trace(episode_data)
                        if trace_data:
                            filename = self._generate_trace_filename(trace_data['meta'])
                            output_path = output_dir / filename
                            
                            # Write trace with deterministic serialization
                            self._write_trace_file(trace_data, output_path)
                            
                            # Update statistics
                            stats['traces_exported'] += 1
                            stats['total_events'] += len(trace_data['timeline'])
                            stats['file_sizes'].append(output_path.stat().st_size)
                            
                            logger.info(f"Exported trace: {filename} ({len(trace_data['timeline'])} events)")
                        
                    except Exception as e:
                        logger.error(f"Failed to process line {line_num}: {e}")
                        stats['failed_exports'] += 1
                        
        except Exception as e:
            logger.error(f"Failed to read episodes file {episodes_file}: {e}")
            return stats
        
        # Log final statistics
        if stats['file_sizes']:
            avg_size = sum(stats['file_sizes']) / len(stats['file_sizes'])
            max_size = max(stats['file_sizes'])
            logger.info(f"Export complete: {stats['traces_exported']} traces, "
                       f"avg size {avg_size:.0f} bytes, max size {max_size:.0f} bytes")
        
        return stats
    
    def convert_episode_to_trace(self, episode_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Convert episode log data to ARC trace format.
        
        Args:
            episode_data: Episode data from JSONL log
            
        Returns:
            Trace data dict or None if conversion failed
        """
        try:
            # Extract basic metadata
            task_id = episode_data.get('task_id', 'unknown')
            seed = episode_data.get('seed', 12345)
            
            # Initialize trace structure
            trace = {
                'version': self.version,
                'meta': self._extract_metadata(episode_data),
                'timeline': []
            }
            
            # Add train_pairs if available
            if 'train_pairs' in episode_data:
                trace['train_pairs'] = self._convert_train_pairs(episode_data['train_pairs'])
            
            # Convert episode events to timeline
            timeline = self._build_timeline(episode_data)
            if not timeline:
                logger.warning(f"No timeline events generated for episode {task_id}")
                return None
                
            trace['timeline'] = timeline
            
            # Update duration_ticks to match max timeline t
            if timeline:
                trace['meta']['duration_ticks'] = max(event.get('t', 0) for event in timeline)
            
            # Compute and set SHA256 hash
            trace['meta']['sha256'] = self._compute_sha256(trace)
            
            return trace
            
        except Exception as e:
            logger.error(f"Failed to convert episode to trace: {e}")
            return None
    
    def _extract_metadata(self, episode_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract metadata for trace from episode data."""
        
        # Get grid dimensions from initial state or defaults
        grid_data = episode_data.get('initial_grid', [[0]])
        if isinstance(grid_data, list) and len(grid_data) > 0:
            grid_h = len(grid_data)
            grid_w = len(grid_data[0]) if isinstance(grid_data[0], list) else 10
        else:
            grid_h, grid_w = 10, 10  # Default ARC grid size
        
        return {
            'task_id': episode_data.get('task_id', 'unknown'),
            'seed': episode_data.get('seed', 12345),
            'grid_w': grid_w,
            'grid_h': grid_h,
            'palette': self.default_palette,
            'duration_ticks': 0,  # Will be set after timeline generation
            'gc_threshold': episode_data.get('gc_threshold', 1000),
            'sha256': '',  # Will be computed later
            'build': {
                'kernel': episode_data.get('build', {}).get('kernel', 'unknown'),
                'configs': episode_data.get('build', {}).get('configs', 'unknown'),
                'scripts': episode_data.get('build', {}).get('scripts', 'unknown')
            }
        }
    
    def _convert_train_pairs(self, train_pairs: List[Dict]) -> List[Dict]:
        """Convert training pairs to trace format."""
        converted = []
        for pair in train_pairs:
            if 'input' in pair and 'output' in pair:
                converted.append({
                    'in': pair['input'],
                    'out': pair['output']
                })
        return converted
    
    def _build_timeline(self, episode_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build chronological timeline of events from episode data."""
        events = []
        current_tick = 0
        tick_increment = 10  # Default tick increment between events
        
        # Extract event sequence from episode data
        episode_events = episode_data.get('events', [])
        if not episode_events and 'steps' in episode_data:
            # Alternative format where steps contain the events
            episode_events = episode_data['steps']
        
        # Initialize with grid state
        initial_grid = episode_data.get('initial_grid')
        if initial_grid:
            events.append({
                't': current_tick,
                'op': 'initGrid',
                'grid': initial_grid
            })
            current_tick += tick_increment
        
        # Process each event in the episode
        for event in episode_events:
            event_type = event.get('type', event.get('event_type', ''))
            timestamp = event.get('timestamp', current_tick)
            
            # Use timestamp if provided, otherwise increment
            if isinstance(timestamp, (int, float)):
                current_tick = int(timestamp)
            
            # Convert different event types
            if event_type == 'hypothesis_scoring' or 'hypotheses' in event:
                events.append(self._create_hypothesis_event(current_tick, event))
                
            elif event_type == 'voi_scoring' or 'voi_bars' in event:
                events.append(self._create_voi_event(current_tick, event))
                
            elif event_type == 'memory_operation' or 'memory_pressure' in event:
                events.append(self._create_memory_event(current_tick, event))
                
            elif event_type == 'crm_operation' or 'crm_event' in event:
                events.append(self._create_crm_event(current_tick, event))
                
            elif event_type == 'grid_edit' or 'grid_patch' in event:
                events.append(self._create_grid_patch_event(current_tick, event))
                
            elif event_type == 'decision' or 'safety_check' in event:
                events.append(self._create_safety_event(current_tick, event))
                
            elif event_type == 'finalize' or 'commit' in event:
                events.append(self._create_commit_event(current_tick, event))
            
            current_tick += tick_increment
        
        # Ensure we have at least initGrid
        if not events:
            events.append({
                't': 0,
                'op': 'initGrid', 
                'grid': [[0] * 10 for _ in range(10)]  # Default empty grid
            })
        
        # Sort events by timestamp and filter out None values
        events = [e for e in events if e is not None]
        events.sort(key=lambda x: x.get('t', 0))
        
        return events
    
    def _create_hypothesis_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create hypothesis event from log data."""
        hypotheses = event.get('hypotheses', event.get('topk', []))
        
        # Convert hypotheses to expected format
        topk = []
        for hyp in hypotheses:
            if isinstance(hyp, dict):
                topk.append({
                    'prog': hyp.get('program', hyp.get('prog', 'unknown')),
                    'mdl': hyp.get('mdl', hyp.get('cost', 0.0)),
                    'cred': hyp.get('credibility', hyp.get('cred', hyp.get('confidence', 0.0)))
                })
        
        return {
            't': t,
            'op': 'hypothesis',
            'topk': topk
        }
    
    def _create_voi_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create value-of-information event from log data."""
        voi_data = event.get('voi_bars', event.get('voi', {}))
        
        bars = []
        if isinstance(voi_data, dict):
            bars = [[label, value] for label, value in voi_data.items()]
        elif isinstance(voi_data, list):
            bars = voi_data
        
        return {
            't': t,
            'op': 'voi',
            'bars': bars
        }
    
    def _create_memory_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create memory pressure event from log data."""
        return {
            't': t,
            'op': 'memory',
            'pressure': event.get('memory_pressure', event.get('pressure', 0.0)),
            'forced_expand_rate': event.get('forced_expand_rate', 0.0)
        }
    
    def _create_crm_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create CRM operation event from log data."""
        return {
            't': t,
            'op': 'crm',
            'event': event.get('crm_event', event.get('operation', 'expand')),
            'ref': event.get('reference', event.get('ref', 'unknown')),
            'reason': event.get('reason', 'context_reconstruction')
        }
    
    def _create_grid_patch_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create grid patch event from log data."""
        patch_data = event.get('grid_patch', event.get('patch', []))
        
        # Convert patch to expected format: [[x, y, colorIdx], ...]
        patch = []
        if isinstance(patch_data, list):
            for p in patch_data:
                if isinstance(p, (list, tuple)) and len(p) >= 3:
                    patch.append([int(p[0]), int(p[1]), int(p[2])])
        
        return {
            't': t,
            'op': 'gridPatch',
            'patch': patch
        }
    
    def _create_safety_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create safety/calibration event from log data."""
        dominance = event.get('dominance_margin', 0.0)
        ece_data = event.get('ece_bin', event.get('calibration', [0.0, 0]))
        
        if not isinstance(ece_data, list):
            ece_data = [0.0, 0]
        
        return {
            't': t,
            'op': 'safety',
            'dominance_margin': dominance,
            'ece_bin': ece_data
        }
    
    def _create_commit_event(self, t: int, event: Dict) -> Dict[str, Any]:
        """Create commit/finalize event from log data."""
        grid = event.get('final_grid', event.get('grid', [[0]]))
        result = event.get('result', event.get('outcome', 'unknown'))
        
        # Map result to expected values
        if result in ['success', 'correct', True]:
            result = 'correct'
        elif result in ['failure', 'wrong', False]:
            result = 'wrong'
        else:
            result = 'wrong'  # Default to wrong for unknown results
        
        return {
            't': t,
            'op': 'commit',
            'grid': grid,
            'result': result
        }
    
    def _generate_trace_filename(self, meta: Dict) -> str:
        """Generate standardized filename for trace."""
        task_id = meta.get('task_id', 'unknown')
        seed = meta.get('seed', 12345)
        
        # Generate a short run_id from timestamp and UUID
        run_id = str(uuid.uuid4()).split('-')[0]
        
        return f"{task_id}_{seed}_{run_id}.json"
    
    def _compute_sha256(self, trace_data: Dict) -> str:
        """Compute SHA256 hash of trace with deterministic serialization."""
        # Create copy without sha256 field for hashing
        trace_copy = json.loads(json.dumps(trace_data))
        if 'meta' in trace_copy and 'sha256' in trace_copy['meta']:
            del trace_copy['meta']['sha256']
        
        # Deterministic serialization
        json_str = json.dumps(trace_copy, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(json_str.encode('utf-8')).hexdigest()
    
    def _write_trace_file(self, trace_data: Dict, output_path: Path):
        """Write trace file with proper formatting."""
        with open(output_path, 'w') as f:
            json.dump(trace_data, f, sort_keys=True, indent=2)


def main():
    """Main entry point for ARC trace export script."""
    parser = argparse.ArgumentParser(
        description="Export ARC episode logs to standardized trace format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Export from single JSONL file
    python scripts/arc_trace_export.py \\
      --episodes artifacts/arc/run_2025-09-03.jsonl \\
      --out traces/
      
    # Export with verbose logging
    python scripts/arc_trace_export.py \\
      --episodes artifacts/arc/mini_arc_live.jsonl \\
      --out traces/showcase/ \\
      --verbose
        """
    )
    
    parser.add_argument(
        '--episodes',
        type=Path,
        required=True,
        help='Path to JSONL file with episode data'
    )
    
    parser.add_argument(
        '--out',
        type=Path,
        required=True,
        help='Output directory for trace files'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # Validate inputs
    if not args.episodes.exists():
        logger.error(f"Episodes file not found: {args.episodes}")
        return 1
    
    if not args.episodes.suffix == '.jsonl':
        logger.error(f"Episodes file must be JSONL format: {args.episodes}")
        return 1
    
    # Run export
    logger.info("Starting ARC trace export")
    start_time = time.time()
    
    exporter = ARCTraceExporter()
    stats = exporter.export_traces(args.episodes, args.out)
    
    duration = time.time() - start_time
    
    # Report results
    logger.info(f"Export completed in {duration:.2f}s")
    logger.info(f"Statistics: {json.dumps(stats, indent=2)}")
    
    if stats['failed_exports'] > 0:
        logger.warning(f"{stats['failed_exports']} episodes failed to export")
        return 1
    
    if stats['traces_exported'] == 0:
        logger.error("No traces were exported successfully")
        return 1
    
    # Check file size constraint
    if stats['file_sizes']:
        max_size = max(stats['file_sizes'])
        if max_size > 500_000:  # 500KB limit
            logger.warning(f"Largest trace file ({max_size} bytes) exceeds 500KB limit")
    
    logger.info(f"Successfully exported {stats['traces_exported']} traces to {args.out}")
    return 0


if __name__ == '__main__':
    sys.exit(main())