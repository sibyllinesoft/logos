"""
Bootstrap contamination kill-switch using direct inline implementation.

This avoids issues with module path resolution by implementing the kill-switch
directly in this file.
"""

import os
import re
import sys
import traceback
from typing import Optional, List, Dict, Any


class ContaminationError(Exception):
    """Raised when contaminated code patterns are detected during import."""
    
    def __init__(self, module_name: str, pattern: str, stack_trace: str):
        self.module_name = module_name
        self.pattern = pattern
        self.stack_trace = stack_trace
        super().__init__(
            f"CONTAMINATION DETECTED: Module '{module_name}' contains pattern '{pattern}'\n"
            f"Stack trace:\n{stack_trace}\n"
            f"Set ALLOW_SIMULATORS=true to bypass (NOT recommended for production)"
        )


class ContaminationKillSwitch:
    """Bootstrap guard system that prevents execution of contaminated code patterns."""
    
    # Denylist regex patterns for contaminated code
    CONTAMINATED_PATTERNS = re.compile(
        r'simulate|mock|synthetic|post_hoc|rehearsal',
        re.IGNORECASE
    )
    
    def __init__(self):
        self.enabled = self._should_enable_killswitch()
        self.blocked_modules: List[str] = []
        
    def _should_enable_killswitch(self) -> bool:
        """Determine if kill-switch should be active based on environment."""
        # Allow simulators if explicitly enabled
        if os.environ.get('ALLOW_SIMULATORS', '').lower() == 'true':
            return False
            
        # Allow simulators during pytest execution
        if os.environ.get('PYTEST_CURRENT_TEST'):
            return False
            
        # Kill-switch active by default in all other cases (production)
        return True
    
    def _is_contaminated_module(self, module_name: str) -> Optional[str]:
        """Check if module name contains contaminated patterns."""
        if not module_name:
            return None
            
        match = self.CONTAMINATED_PATTERNS.search(module_name)
        return match.group() if match else None
    
    def _get_import_stack(self) -> str:
        """Get formatted stack trace for import location."""
        stack = traceback.format_stack()
        # Filter out sitecustomize.py frames for cleaner trace
        filtered_stack = [
            frame for frame in stack 
            if 'sitecustomize.py' not in frame
        ]
        return ''.join(filtered_stack[-5:])  # Last 5 frames for context
    
    def check_module_import(self, fullname: str) -> None:
        """Check if module import should be blocked due to contamination."""
        if not self.enabled:
            return
            
        contaminated_pattern = self._is_contaminated_module(fullname)
        if contaminated_pattern:
            self.blocked_modules.append(fullname)
            stack_trace = self._get_import_stack()
            raise ContaminationError(fullname, contaminated_pattern, stack_trace)


# Global kill-switch instance
_kill_switch = ContaminationKillSwitch()


# Store original import function and install override
import builtins
_original_import = builtins.__import__

def custom_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Custom import function that checks for contamination."""
    # Check for contamination before importing
    _kill_switch.check_module_import(name)
    
    # If we get here, proceed with normal import
    return _original_import(name, globals, locals, fromlist, level)

# Override __import__ for protection
builtins.__import__ = custom_import


def get_killswitch_status() -> Dict[str, Any]:
    """Get current kill-switch status for debugging/monitoring."""
    return {
        'enabled': _kill_switch.enabled,
        'blocked_modules': _kill_switch.blocked_modules.copy(),
        'allow_simulators': os.environ.get('ALLOW_SIMULATORS', 'false'),
        'pytest_active': bool(os.environ.get('PYTEST_CURRENT_TEST')),
        'contaminated_patterns': _kill_switch.CONTAMINATED_PATTERNS.pattern
    }


def disable_killswitch_temporarily():
    """Temporarily disable kill-switch (for emergency debugging only)."""
    global _kill_switch
    _kill_switch.enabled = False
    return "Kill-switch temporarily disabled - USE WITH EXTREME CAUTION"


# Set global marker that kill-switch is active
_KILLSWITCH_ACTIVE = True

# Log kill-switch activation for audit trail
if _kill_switch.enabled:
    import warnings
    warnings.warn(
        "Contamination kill-switch ACTIVE - blocking simulate/mock/synthetic/post_hoc/rehearsal patterns",
        UserWarning,
        stacklevel=2
    )