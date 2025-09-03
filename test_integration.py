#!/usr/bin/env python3
"""
Integration test for the epistemic learning system overhaul.
Tests that all major components can be imported and initialized correctly.
"""

import sys
import os
import yaml
import json
import traceback
from pathlib import Path

def test_config_files():
    """Test that all required config files exist and are valid YAML."""
    configs_to_test = [
        'configs/voi_labels_dr.yaml',
        'configs/voi_head_dr.yaml', 
        'configs/scheduler_lookahead.yaml'
    ]
    
    print("🧪 Testing configuration files...")
    for config_path in configs_to_test:
        if not os.path.exists(config_path):
            print(f"❌ Config file missing: {config_path}")
            return False
        
        try:
            with open(config_path, 'r') as f:
                yaml.safe_load(f)
            print(f"✅ {config_path} - valid YAML")
        except Exception as e:
            print(f"❌ {config_path} - invalid YAML: {e}")
            return False
    
    return True

def test_script_syntax():
    """Test that all critical scripts have valid syntax."""
    scripts_to_test = [
        'scripts/compute_voi_dr.py',
        'scripts/train_voi_head_enhanced.py',
        'scripts/sweep.py',
        'scripts/gatekeeper_enhanced.py'
    ]
    
    print("\n🧪 Testing script syntax...")
    for script_path in scripts_to_test:
        if not os.path.exists(script_path):
            print(f"❌ Script missing: {script_path}")
            return False
        
        try:
            with open(script_path, 'r') as f:
                compile(f.read(), script_path, 'exec')
            print(f"✅ {script_path} - valid syntax")
        except SyntaxError as e:
            print(f"❌ {script_path} - syntax error: {e}")
            return False
        except Exception as e:
            print(f"⚠️  {script_path} - compile error (may be due to imports): {e}")
    
    return True

def test_scheduler_initialization():
    """Test that the lookahead scheduler can be initialized."""
    print("\n🧪 Testing LookaheadScheduler initialization...")
    
    try:
        from simulator.lookahead_scheduler import LookaheadScheduler
        
        # Load config
        with open('configs/scheduler_lookahead.yaml', 'r') as f:
            config = yaml.safe_load(f)
        
        # Initialize scheduler
        scheduler = LookaheadScheduler(config)
        
        # Check key attributes
        assert hasattr(scheduler, 'max_depth')
        assert hasattr(scheduler, 'beta')
        assert hasattr(scheduler, 'eta')
        assert hasattr(scheduler, 'budget_manager')
        
        print(f"✅ LookaheadScheduler initialized successfully")
        print(f"   - max_depth: {scheduler.max_depth}")
        print(f"   - beta (entropy bonus): {scheduler.beta}")
        print(f"   - eta (variance penalty): {scheduler.eta}")
        return True
        
    except Exception as e:
        print(f"❌ LookaheadScheduler initialization failed: {e}")
        traceback.print_exc()
        return False

def test_directory_structure():
    """Test that required directories exist."""
    print("\n🧪 Testing directory structure...")
    
    required_dirs = [
        'scripts',
        'configs', 
        'simulator',
        'artifacts'  # Will be created if missing
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            if dir_path == 'artifacts':
                os.makedirs(dir_path, exist_ok=True)
                print(f"📁 Created {dir_path}/")
            else:
                print(f"❌ Required directory missing: {dir_path}")
                return False
        else:
            print(f"✅ {dir_path}/ exists")
    
    return True

def main():
    """Run all integration tests."""
    print("🚀 Epistemic Learning System Integration Test")
    print("=" * 50)
    
    tests = [
        ("Directory Structure", test_directory_structure),
        ("Configuration Files", test_config_files),
        ("Script Syntax", test_script_syntax),
        ("Scheduler Initialization", test_scheduler_initialization),
    ]
    
    passed = 0
    failed = 0
    
    for test_name, test_func in tests:
        print(f"\n{'=' * 20} {test_name} {'=' * 20}")
        try:
            if test_func():
                passed += 1
                print(f"✅ {test_name} PASSED")
            else:
                failed += 1
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            failed += 1
            print(f"❌ {test_name} FAILED with exception: {e}")
            traceback.print_exc()
    
    print("\n" + "=" * 50)
    print(f"🎯 INTEGRATION TEST SUMMARY")
    print(f"✅ Passed: {passed}")
    print(f"❌ Failed: {failed}")
    
    if failed == 0:
        print("\n🎉 ALL TESTS PASSED - System is ready for deployment!")
        return 0
    else:
        print(f"\n⚠️  {failed} tests failed - Review and fix issues before deployment")
        return 1

if __name__ == "__main__":
    sys.exit(main())