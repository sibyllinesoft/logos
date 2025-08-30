#!/bin/bash
# Entrypoint script for Constrained S-Expression Agent container
# Ensures reproducible execution with proper logging

set -euo pipefail

# Initialize logging
exec > >(tee -a /home/agent/constrained-sexp-agent/artifacts/execution.log)
exec 2>&1

echo "🚀 Constrained S-Expression Agent Container Starting"
echo "Timestamp: $(date -Iseconds)"
echo "Container ID: $(hostname)"
echo "Python version: $(python3 --version)"
echo "Working directory: $(pwd)"

# Set up environment
export PYTHONPATH="/home/agent/constrained-sexp-agent:${PYTHONPATH:-}"
export PYTHONHASHSEED=0

# Create signed boot transcript for hermeticity
BOOT_TRANSCRIPT="/home/agent/constrained-sexp-agent/artifacts/boot_transcript.json"
cat > "$BOOT_TRANSCRIPT" << EOF
{
  "timestamp": "$(date -Iseconds)",
  "container_id": "$(hostname)",
  "python_version": "$(python3 --version)",
  "working_directory": "$(pwd)",
  "environment": {
    "PYTHONPATH": "$PYTHONPATH",
    "PYTHONHASHSEED": "$PYTHONHASHSEED"
  },
  "git_info": {
    "commit": "$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')",
    "branch": "$(git branch --show-current 2>/dev/null || echo 'unknown')",
    "dirty": $(git diff --quiet 2>/dev/null && echo false || echo true)
  },
  "system_info": {
    "hostname": "$(hostname)",
    "kernel": "$(uname -r)",
    "architecture": "$(uname -m)"
  }
}
EOF

# Generate checksum of transcript for integrity
echo "Boot transcript checksum: $(sha256sum "$BOOT_TRANSCRIPT" | cut -d' ' -f1)"

# Default command: run variant if specified, otherwise interactive shell
if [[ $# -eq 0 ]]; then
    echo "No command specified. Available options:"
    echo "  ./scripts/run_variant.sh V1 --episodes 10"
    echo "  python -m pytest tests/"
    echo "  bash (interactive shell)"
    exec bash
else
    # Execute provided command
    echo "Executing command: $*"
    exec "$@"
fi