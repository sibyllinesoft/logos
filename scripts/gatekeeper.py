#!/usr/bin/env python3
"""
Gatekeeper Script - Backward Compatibility Adapter

This module provides backward compatibility for legacy gatekeeper usage
while delegating to the unified implementation in src/.

DEPRECATED: This compatibility layer will be removed in V10.
Use src.gatekeeper_unified.UnifiedGatekeeper directly.
"""

import sys
from pathlib import Path

# Add src to path for unified gatekeeper import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from gatekeeper_unified import run_gatekeeper_v2 as run_gatekeeper
except ImportError:
    print("ERROR: Could not import unified gatekeeper. Check src/ directory.", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Legacy Gatekeeper V2 Adapter")
    parser.add_argument("--report", required=True, help="Report file path")
    parser.add_argument("--ci-config", help="CI configuration file")
    
    args = parser.parse_args()
    
    success = run_gatekeeper(args.report, args.ci_config)
    sys.exit(0 if success else 1)