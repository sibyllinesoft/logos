#!/usr/bin/env python3
"""
Mock replay script for testing trace validation workflow.

This script simulates trace replay by creating mock PNG frames.
In production, this would be replaced with the actual replay system.

Usage:
    python scripts/mock_replay.py --trace-file trace.json --output-dir frames/ --frame-format png
"""

import argparse
import json
from pathlib import Path
import sys

def create_mock_frame(output_path: Path, width: int = 100, height: int = 100):
    """Create a simple mock PNG frame."""
    try:
        from PIL import Image, ImageDraw
        
        # Create a simple colored image
        img = Image.new('RGB', (width, height), color='lightblue')
        draw = ImageDraw.Draw(img)
        
        # Draw a simple pattern
        draw.rectangle([10, 10, width-10, height-10], outline='darkblue', width=2)
        draw.text((20, 20), "Mock Frame", fill='darkblue')
        
        img.save(output_path)
        return True
        
    except ImportError:
        # Fallback: create a simple text file if PIL not available
        with open(output_path.with_suffix('.txt'), 'w') as f:
            f.write("Mock frame data (PIL not available)")
        return False

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Mock trace replay")
    parser.add_argument('--trace-file', required=True, help='Input trace file')
    parser.add_argument('--output-dir', required=True, help='Output directory')
    parser.add_argument('--frame-format', default='png', help='Frame format')
    
    args = parser.parse_args()
    
    trace_path = Path(args.trace_file)
    output_dir = Path(args.output_dir)
    
    if not trace_path.exists():
        print(f"Error: Trace file not found: {trace_path}")
        return 1
        
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load trace to get some basic info
        with open(trace_path, 'r') as f:
            trace_data = json.load(f)
            
        meta = trace_data.get('meta', {})
        duration = meta.get('duration_ticks', 60)
        
        # Create mock frames at key timesteps
        frame_interval = max(1, duration // 10)  # About 10 frames
        frames_created = 0
        
        for t in range(0, duration + 1, frame_interval):
            frame_name = f"frame_{t:05d}.{args.frame_format}"
            frame_path = output_dir / frame_name
            
            if create_mock_frame(frame_path):
                frames_created += 1
            else:
                # Create text file as fallback
                with open(output_dir / f"frame_{t:05d}.txt", 'w') as f:
                    f.write(f"Mock frame at t={t}")
                frames_created += 1
                
        print(f"Mock replay complete: {frames_created} frames created")
        return 0
        
    except Exception as e:
        print(f"Mock replay error: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main())