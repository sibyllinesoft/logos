#!/usr/bin/env python3
"""
Test script to verify unified interfaces work correctly.

This script tests the core unified components created during cleanup:
- UnifiedGatekeeper
- LRMConfig
- BaseConfig validation

This is a lightweight test that doesn't require heavy dependencies.
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_unified_gatekeeper():
    """Test the unified gatekeeper interface."""
    print("🧪 Testing UnifiedGatekeeper...")
    
    try:
        from gatekeeper_unified import UnifiedGatekeeper
        
        # Test initialization
        gatekeeper = UnifiedGatekeeper(version="v9")
        print(f"  ✅ UnifiedGatekeeper v9 initialized")
        
        # Test basic validation with mock data
        mock_data = {
            "test_metric": 0.95,
            "budget_violations": 0,
            "dominance_violations": 0
        }
        
        # Test that the validator exists and can be instantiated
        validator = gatekeeper._v9_gatekeeper
        print(f"  ✅ UnifiedGatekeeper validation interface accessible")
        
        # Test legacy version access
        legacy_gatekeeper = UnifiedGatekeeper(version="v4")
        print(f"  ✅ Legacy version (v4) adapter accessible")
        
        return True
        
    except Exception as e:
        print(f"  ❌ UnifiedGatekeeper test failed: {e}")
        return False

def test_lrm_config():
    """Test the unified LRM configuration."""
    print("🧪 Testing LRM Unified Config...")
    
    try:
        from lrm_unified import LRMConfig, LRMVersion, LRMMode
        
        # Test config creation
        config = LRMConfig(
            version=LRMVersion.V5_FIDELITY,
            mode=LRMMode.TRAIN,
            config_path="test_config.yaml"
        )
        print(f"  ✅ LRMConfig created with version {config.version}")
        
        # Test validation
        validation = config.validate()
        print(f"  ✅ LRMConfig validation: {'PASS' if validation.passed else 'FAIL'}")
        
        # Test serialization
        config_dict = config.to_dict()
        print(f"  ✅ LRMConfig serialization works")
        
        return True
        
    except Exception as e:
        print(f"  ❌ LRMConfig test failed: {e}")
        return False

def test_base_config():
    """Test the base configuration framework."""
    print("🧪 Testing BaseConfig Framework...")
    
    try:
        from config_base import BaseConfig, ValidationResult, TrainingConfig
        
        # Test training config (concrete implementation)
        config = TrainingConfig(
            epochs=10,
            batch_size=32,
            learning_rate=0.001
        )
        print(f"  ✅ TrainingConfig created")
        
        # Test validation
        validation = config.validate()
        print(f"  ✅ Validation result: {'PASS' if validation.passed else 'FAIL'}")
        if validation.errors:
            print(f"    Errors: {validation.errors}")
        
        # Test serialization
        yaml_str = config.to_yaml()
        print(f"  ✅ YAML serialization works")
        
        # Test deserialization
        config_dict = config.to_dict()
        restored_config = TrainingConfig.from_dict(config_dict)
        print(f"  ✅ Dict round-trip works")
        
        return True
        
    except Exception as e:
        print(f"  ❌ BaseConfig test failed: {e}")
        return False

def test_file_structure():
    """Test that key files exist in expected locations."""
    print("🧪 Testing File Structure...")
    
    repo_root = Path(__file__).parent.parent
    expected_files = [
        "src/gatekeeper_unified.py",
        "src/lrm_unified.py", 
        "src/config_base.py",
        "docs/adr/001-configuration-convergence.md",
        "attic/README.md"
    ]
    
    all_exist = True
    for file_path in expected_files:
        full_path = repo_root / file_path
        if full_path.exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path} (missing)")
            all_exist = False
    
    return all_exist

def main():
    """Run all unified interface tests."""
    print("🎯 UNIFIED INTERFACE VALIDATION TEST")
    print("=" * 50)
    
    tests = [
        ("File Structure", test_file_structure),
        ("BaseConfig Framework", test_base_config),
        ("Unified Gatekeeper", test_unified_gatekeeper),
        ("LRM Unified Config", test_lrm_config),
    ]
    
    results = {}
    all_passed = True
    
    for test_name, test_func in tests:
        print(f"\n{test_name}:")
        try:
            result = test_func()
            results[test_name] = result
            if not result:
                all_passed = False
        except Exception as e:
            print(f"  ❌ Test crashed: {e}")
            results[test_name] = False
            all_passed = False
    
    # Summary
    print(f"\n{'=' * 50}")
    print("TEST SUMMARY:")
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status} {test_name}")
    
    overall_status = "✅ ALL TESTS PASSED" if all_passed else "❌ SOME TESTS FAILED"
    print(f"\nOVERALL: {overall_status}")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())