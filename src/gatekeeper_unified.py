#!/usr/bin/env python3
"""
Unified Gatekeeper - Consolidated Version Management

This module provides a single interface for all gatekeeper functionality,
with version-specific adapters for backward compatibility.

Design Philosophy:
- V9 implementation is the canonical source of truth
- Legacy versions (V2, V4, V5) are supported via adapters
- All duplicate logic has been eliminated
- Public APIs preserved for backward compatibility
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
import warnings

# Import the canonical V9 implementation
try:
    from ..scripts.gatekeeper_v9 import (
        V9Gatekeeper,
        GateResult,
        ValidationReport,
        run_gatekeeper as _run_v9_gatekeeper
    )
except ImportError:
    # Fallback import path for direct execution
    sys.path.append(str(Path(__file__).parent.parent))
    from scripts.gatekeeper_v9 import (
        V9Gatekeeper,
        GateResult, 
        ValidationReport,
        run_gatekeeper as _run_v9_gatekeeper
    )


class UnifiedGatekeeper:
    """
    Unified interface for all gatekeeper versions.
    
    Provides backward compatibility while using V9 as canonical implementation.
    """
    
    def __init__(self, version: str = "v9"):
        self.version = version
        self._v9_gatekeeper = V9Gatekeeper()
    
    def validate(self, data: Dict[str, Any], config: Optional[Dict] = None) -> ValidationReport:
        """
        Main validation entry point with version adaptation.
        
        Args:
            data: Experiment data to validate
            config: Optional configuration overrides
            
        Returns:
            ValidationReport with unified format
        """
        if self.version == "v9":
            return self._v9_gatekeeper.validate(data, config)
        else:
            # Adapt legacy versions to V9 format
            return self._adapt_legacy_validation(data, config)
    
    def _adapt_legacy_validation(self, data: Dict[str, Any], config: Optional[Dict]) -> ValidationReport:
        """
        Adapter pattern for legacy gatekeeper versions.
        
        Translates legacy data formats to V9 format, processes with V9 logic,
        then translates results back if needed.
        """
        warnings.warn(
            f"Using legacy gatekeeper version {self.version}. "
            "Consider migrating to V9 for full feature support.",
            DeprecationWarning,
            stacklevel=2
        )
        
        # Transform legacy data to V9 format
        adapted_data = self._transform_to_v9_format(data)
        
        # Use V9 validation logic
        result = self._v9_gatekeeper.validate(adapted_data, config)
        
        # Transform result back to legacy format if needed
        return self._transform_to_legacy_format(result)
    
    def _transform_to_v9_format(self, legacy_data: Dict[str, Any]) -> Dict[str, Any]:
        """Transform legacy data formats to V9 compatible format."""
        v9_data = legacy_data.copy()
        
        # Common transformations for legacy versions
        if self.version in ["v2", "v4", "v5"]:
            # Map legacy metric names to V9 names
            legacy_mappings = {
                "utility_gain": "utility_uplift",
                "query_savings": "query_reduction", 
                "calibration_error": "ece",
                "dominance_count": "dominance_violations"
            }
            
            for legacy_key, v9_key in legacy_mappings.items():
                if legacy_key in v9_data:
                    v9_data[v9_key] = v9_data.pop(legacy_key)
        
        return v9_data
    
    def _transform_to_legacy_format(self, v9_result: ValidationReport) -> ValidationReport:
        """Transform V9 results back to legacy format if needed."""
        # For now, V9 format is comprehensive enough for all legacy uses
        return v9_result


# Backward compatibility functions for legacy gatekeeper versions
def run_gatekeeper_v2(report_path: str, config_path: str = None) -> bool:
    """Backward compatibility adapter for gatekeeper V2."""
    warnings.warn(
        "run_gatekeeper_v2 is deprecated. Use UnifiedGatekeeper with version='v2'",
        DeprecationWarning,
        stacklevel=2
    )
    
    gatekeeper = UnifiedGatekeeper(version="v2")
    
    # Load legacy report format
    with open(report_path) as f:
        import json
        data = json.load(f)
    
    result = gatekeeper.validate(data)
    return result.passed


def run_gatekeeper_v4(report_path: str, config_path: str = None) -> bool:
    """Backward compatibility adapter for gatekeeper V4."""
    warnings.warn(
        "run_gatekeeper_v4 is deprecated. Use UnifiedGatekeeper with version='v4'", 
        DeprecationWarning,
        stacklevel=2
    )
    
    gatekeeper = UnifiedGatekeeper(version="v4")
    
    with open(report_path) as f:
        import json
        data = json.load(f)
    
    result = gatekeeper.validate(data)
    return result.passed


def run_gatekeeper_v5(report_path: str, config_path: str = None) -> bool:
    """Backward compatibility adapter for gatekeeper V5."""
    warnings.warn(
        "run_gatekeeper_v5 is deprecated. Use UnifiedGatekeeper with version='v5'",
        DeprecationWarning,
        stacklevel=2  
    )
    
    gatekeeper = UnifiedGatekeeper(version="v5")
    
    with open(report_path) as f:
        import json
        data = json.load(f)
    
    result = gatekeeper.validate(data)
    return result.passed


# Default to V9 implementation
def run_gatekeeper(report_path: str, config_path: str = None, version: str = "v9") -> bool:
    """
    Unified gatekeeper entry point.
    
    Args:
        report_path: Path to report file
        config_path: Optional config file path
        version: Gatekeeper version to use (default: v9)
        
    Returns:
        bool: True if all gates pass
    """
    if version == "v9":
        return _run_v9_gatekeeper(report_path, config_path)
    else:
        gatekeeper = UnifiedGatekeeper(version=version)
        with open(report_path) as f:
            import json
            data = json.load(f)
        result = gatekeeper.validate(data)
        return result.passed


# Export unified interface
__all__ = [
    'UnifiedGatekeeper',
    'run_gatekeeper',
    'run_gatekeeper_v2',  # deprecated
    'run_gatekeeper_v4',  # deprecated 
    'run_gatekeeper_v5',  # deprecated
    'GateResult',
    'ValidationReport'
]