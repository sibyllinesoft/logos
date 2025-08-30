#!/bin/bash
# Generate Teacher Traces Script
# Constrained S-Expression Agent System
#
# Generates optimal traces from all three teacher solvers for training data.
# Usage: ./scripts/make_teacher_traces.sh [num_episodes] [output_dir]

set -euo pipefail

# Configuration
NUM_EPISODES=${1:-100}
OUTPUT_DIR=${2:-"data/teacher_traces"}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

echo "🧠 Teacher Trace Generation Script"
echo "   Episodes: $NUM_EPISODES"
echo "   Output: $OUTPUT_DIR"
echo "   Project Root: $PROJECT_ROOT"

# Ensure output directory exists
mkdir -p "$OUTPUT_DIR"

# Add project root to Python path
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

# Generate traces using Python script
echo "📊 Generating teacher traces..."
python3 "$SCRIPT_DIR/generate_traces.py" \
    --num-episodes "$NUM_EPISODES" \
    --output-dir "$OUTPUT_DIR" \
    --seed 12345

# Validate generated files
echo "✅ Validating generated traces..."
trace_files=$(find "$OUTPUT_DIR" -name "*.jsonl" | wc -l)
echo "   Generated $trace_files trace files"

if [ "$trace_files" -eq 0 ]; then
    echo "❌ No trace files generated!"
    exit 1
fi

# Show sample of generated data
echo "📄 Sample trace data:"
head -n 2 "$OUTPUT_DIR"/*.jsonl | head -n 1

echo "🎉 Teacher trace generation completed successfully!"
echo "   Files: $OUTPUT_DIR/*.jsonl"
echo "   Total size: $(du -sh "$OUTPUT_DIR" | cut -f1)"