#!/usr/bin/env python3
"""
Quarantine Runtime Guard
Automatically detects and aborts attempts to access quarantined artifacts

Generated: 2025-09-06T10:05:02.106853
Quarantine Date: 2025-09-06
"""

import os
import sys
from pathlib import Path

QUARANTINE_PATHS = {
    "artifacts/_quarantine_2025-09-06"
}

def check_quarantine_access(file_path):
    """Check if a file path attempts to access quarantined content"""
    path_str = str(file_path)
    
    for quarantine_path in QUARANTINE_PATHS:
        if quarantine_path in path_str:
            print(f"🚨 QUARANTINE VIOLATION DETECTED!")
            print(f"   Attempted access to: {file_path}")
            print(f"   Quarantine path: {quarantine_path}")
            print(f"   This artifact was quarantined on 2025-09-06")
            print(f"   Use clean artifacts from artifacts/contamination/step6_provenance/clean_artifacts.csv")
            sys.exit(1)

def install_import_hook():
    """Install a global import hook to catch quarantine access"""
    import importlib.util
    import importlib.machinery
    
    original_find_spec = importlib.util.find_spec
    
    def guarded_find_spec(name, package=None):
        if name and "_quarantine_" in name:
            check_quarantine_access(name)
        return original_find_spec(name, package)
    
    importlib.util.find_spec = guarded_find_spec

# Install the guard when this module is imported
install_import_hook()

if __name__ == "__main__":
    print("Quarantine guard installed successfully")
    print(f"Monitoring quarantine paths: {QUARANTINE_PATHS}")
