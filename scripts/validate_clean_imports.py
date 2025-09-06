#!/usr/bin/env python3
"""
Clean Implementation Validation Script
======================================

Validates that only clean implementations are being used, not quarantined ones.
Part of the binding resolution system from TODO.md.

Created: 2025-09-06
"""

import json
import sys
import glob
import os
from pathlib import Path

def validate_imports_witness():
    """Validate that witness files show only clean imports."""
    
    print("🔍 Validating import witnesses...")
    
    # Find all imports_loaded.json files
    witness_files = glob.glob("**/imports_loaded.json", recursive=True)
    
    if not witness_files:
        print("❌ No import witness files found")
        return False
    
    print(f"Found {len(witness_files)} witness files")
    
    all_valid = True
    
    for witness_file in witness_files:
        print(f"  Checking: {witness_file}")
        
        try:
            with open(witness_file, 'r') as f:
                data = json.load(f)
            
            imports_loaded = data.get('imports_loaded', [])
            stage_a_impl = data.get('stage_a_impl', '')
            
            # Check for quarantined module
            bad_imports = [imp for imp in imports_loaded if 'simulator/automated_staging_system.py' in imp]
            
            if bad_imports:
                print(f"    ❌ QUARANTINED MODULE DETECTED: {bad_imports}")
                all_valid = False
            else:
                print(f"    ✅ No quarantined modules")
            
            # Check implementation resolution
            if 'clean_automated_staging_system' in stage_a_impl:
                print(f"    ✅ Clean implementation: {stage_a_impl}")
            else:
                print(f"    ⚠️  Unexpected implementation: {stage_a_impl}")
                
        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"    ❌ Failed to read witness file: {e}")
            all_valid = False
    
    return all_valid

def validate_quarantine_intact():
    """Validate that quarantine stub is intact and blocks imports."""
    
    print("\n🚫 Validating quarantine integrity...")
    
    quarantine_file = "simulator/automated_staging_system.py"
    
    if not os.path.exists(quarantine_file):
        print("❌ Quarantine stub missing")
        return False
    
    try:
        with open(quarantine_file, 'r') as f:
            content = f.read()
        
        # Check for quarantine markers
        if "CONTAMINATION QUARANTINE STUB" in content and "ContaminationError" in content:
            print("✅ Quarantine stub intact")
            return True
        else:
            print("❌ Quarantine stub corrupted")
            return False
            
    except Exception as e:
        print(f"❌ Failed to validate quarantine: {e}")
        return False

def validate_smoke_test():
    """Smoke test: verify clean module can be imported."""
    
    print("\n🧪 Running smoke test...")
    
    try:
        import sys
        import importlib
        
        # Add current directory to path for import
        if '.' not in sys.path:
            sys.path.insert(0, '.')
            
        module = importlib.import_module('simulator.clean_automated_staging_system')
        
        if hasattr(module, 'StageACollector'):
            print("✅ Clean module imports successfully")
            print("✅ StageACollector alias available")
            return True
        else:
            print("❌ StageACollector alias missing")
            return False
            
    except ImportError as e:
        print(f"❌ Failed to import clean module: {e}")
        return False

def main():
    """Main validation routine."""
    
    print("🚀 CLEAN IMPLEMENTATION VALIDATION")
    print("=" * 50)
    
    # Change to project root
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    os.chdir(project_root)
    
    print(f"Working directory: {os.getcwd()}")
    
    # Run all validations
    imports_valid = validate_imports_witness()
    quarantine_valid = validate_quarantine_intact()
    smoke_valid = validate_smoke_test()
    
    # Final result
    print("\n📊 VALIDATION SUMMARY")
    print("=" * 30)
    print(f"Import witnesses: {'✅ PASS' if imports_valid else '❌ FAIL'}")
    print(f"Quarantine integrity: {'✅ PASS' if quarantine_valid else '❌ FAIL'}")
    print(f"Smoke test: {'✅ PASS' if smoke_valid else '❌ FAIL'}")
    
    all_passed = imports_valid and quarantine_valid and smoke_valid
    
    print(f"\n🎯 OVERALL RESULT: {'✅ ALL VALIDATIONS PASSED' if all_passed else '❌ VALIDATIONS FAILED'}")
    
    if not all_passed:
        print("\n🔧 REMEDIATION:")
        print("- Run: python3 -m simulator.config_aware_orchestrator")
        print("- Or set: LRM_STAGE_A_IMPL=simulator.clean_automated_staging_system:StageACollector")
        print("- Check: configs/epsilon_020_experimental_protocol.yaml")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)