#!/usr/bin/env python3
"""
Test suite for contamination kill-switch system.

This test suite validates that the runtime kill-switch correctly blocks
contaminated code patterns while allowing legitimate code execution.
"""

import os
import sys
import subprocess
import tempfile
import textwrap
from pathlib import Path


class ContaminationKillSwitchTester:
    """Test suite for the contamination kill-switch system."""
    
    def __init__(self):
        self.test_results = []
        self.failed_tests = []
        
    def run_python_with_env(self, code: str, env_vars: dict = None) -> tuple[int, str, str]:
        """Run Python code with specified environment variables."""
        env = os.environ.copy()
        # Always add PYTHONPATH to find local sitecustomize
        current_dir = os.getcwd()
        env['PYTHONPATH'] = f"{current_dir}:{env.get('PYTHONPATH', '')}"
        if env_vars:
            env.update(env_vars)
            
        # Create temporary Python file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(code)
            temp_file = f.name
            
        try:
            # Run Python with the temporary file
            result = subprocess.run(
                [sys.executable, temp_file],
                capture_output=True,
                text=True,
                env=env,
                timeout=10
            )
            return result.returncode, result.stdout, result.stderr
        finally:
            # Clean up temporary file
            Path(temp_file).unlink()
    
    def test_killswitch_blocks_contaminated_imports(self):
        """Test that kill-switch blocks imports with contaminated patterns."""
        print("Testing kill-switch blocks contaminated imports...")
        
        test_code = textwrap.dedent("""
            import sys
            print("Before import")
            
            try:
                # This should be blocked by the kill-switch
                import simulate_something
                print("ERROR: Import should have been blocked!")
                sys.exit(1)
            except Exception as e:
                if "CONTAMINATION DETECTED" in str(e):
                    print("SUCCESS: Kill-switch blocked contaminated import")
                    print(f"Error: {e}")
                    sys.exit(0)
                else:
                    print(f"UNEXPECTED ERROR: {e}")
                    sys.exit(1)
        """)
        
        returncode, stdout, stderr = self.run_python_with_env(test_code)
        
        if returncode == 0 and "SUCCESS: Kill-switch blocked contaminated import" in stdout:
            self.test_results.append("✅ Kill-switch blocks contaminated imports")
            return True
        else:
            self.failed_tests.append(f"❌ Kill-switch failed to block contaminated imports: {stderr}")
            return False
    
    def test_killswitch_allows_legitimate_imports(self):
        """Test that kill-switch allows legitimate imports."""
        print("Testing kill-switch allows legitimate imports...")
        
        test_code = textwrap.dedent("""
            import sys
            import os  # This should be allowed
            import json  # This should be allowed
            
            print("SUCCESS: Legitimate imports allowed")
            sys.exit(0)
        """)
        
        returncode, stdout, stderr = self.run_python_with_env(test_code)
        
        if returncode == 0 and "SUCCESS: Legitimate imports allowed" in stdout:
            self.test_results.append("✅ Kill-switch allows legitimate imports")
            return True
        else:
            self.failed_tests.append(f"❌ Kill-switch blocked legitimate imports: {stderr}")
            return False
    
    def test_allow_simulators_bypass(self):
        """Test that ALLOW_SIMULATORS=true bypasses kill-switch."""
        print("Testing ALLOW_SIMULATORS bypass...")
        
        test_code = textwrap.dedent("""
            import sys
            print("Before import with ALLOW_SIMULATORS=true")
            
            try:
                import mock_module  # Should be allowed with bypass
                print("SUCCESS: Simulator allowed with bypass flag")
                sys.exit(0)
            except Exception as e:
                if "CONTAMINATION DETECTED" in str(e):
                    print("ERROR: Kill-switch should have been bypassed!")
                    sys.exit(1)
                else:
                    print(f"UNEXPECTED ERROR: {e}")
                    sys.exit(1)
        """)
        
        returncode, stdout, stderr = self.run_python_with_env(
            test_code, 
            env_vars={"ALLOW_SIMULATORS": "true"}
        )
        
        if returncode == 0 and "SUCCESS: Simulator allowed with bypass flag" in stdout:
            self.test_results.append("✅ ALLOW_SIMULATORS bypass works")
            return True
        else:
            self.failed_tests.append(f"❌ ALLOW_SIMULATORS bypass failed: {stderr}")
            return False
    
    def test_pytest_context_bypass(self):
        """Test that pytest context bypasses kill-switch."""
        print("Testing pytest context bypass...")
        
        test_code = textwrap.dedent("""
            import sys
            print("Before import in pytest context")
            
            try:
                import synthetic_test_data  # Should be allowed in pytest
                print("SUCCESS: Simulator allowed in pytest context")
                sys.exit(0)
            except Exception as e:
                if "CONTAMINATION DETECTED" in str(e):
                    print("ERROR: Kill-switch should have been bypassed in pytest!")
                    sys.exit(1)
                else:
                    print(f"UNEXPECTED ERROR: {e}")
                    sys.exit(1)
        """)
        
        returncode, stdout, stderr = self.run_python_with_env(
            test_code,
            env_vars={"PYTEST_CURRENT_TEST": "test_something::test_case"}
        )
        
        if returncode == 0 and "SUCCESS: Simulator allowed in pytest context" in stdout:
            self.test_results.append("✅ Pytest context bypass works")
            return True
        else:
            self.failed_tests.append(f"❌ Pytest context bypass failed: {stderr}")
            return False
    
    def test_killswitch_status_query(self):
        """Test that kill-switch status can be queried."""
        print("Testing kill-switch status query...")
        
        test_code = textwrap.dedent("""
            import sys
            
            try:
                import sitecustomize
                status = sitecustomize.get_killswitch_status()
                
                required_keys = ['enabled', 'blocked_modules', 'allow_simulators', 
                               'pytest_active', 'contaminated_patterns']
                
                for key in required_keys:
                    if key not in status:
                        print(f"ERROR: Missing key {key} in status")
                        sys.exit(1)
                
                print("SUCCESS: Kill-switch status query works")
                print(f"Status: {status}")
                sys.exit(0)
            except Exception as e:
                print(f"ERROR: Kill-switch status query failed: {e}")
                sys.exit(1)
        """)
        
        returncode, stdout, stderr = self.run_python_with_env(test_code)
        
        if returncode == 0 and "SUCCESS: Kill-switch status query works" in stdout:
            self.test_results.append("✅ Kill-switch status query works")
            return True
        else:
            self.failed_tests.append(f"❌ Kill-switch status query failed: {stderr}")
            return False
    
    def test_multiple_contaminated_patterns(self):
        """Test that kill-switch blocks various contaminated patterns."""
        print("Testing multiple contaminated patterns...")
        
        patterns_to_test = ["simulate", "mock", "synthetic", "post_hoc", "rehearsal"]
        
        for pattern in patterns_to_test:
            test_code = textwrap.dedent(f"""
                import sys
                
                try:
                    import {pattern}_module
                    print("ERROR: Should have been blocked!")
                    sys.exit(1)
                except Exception as error:
                    if "CONTAMINATION DETECTED" in str(error) and "{pattern}" in str(error).lower():
                        print("SUCCESS: Pattern '{pattern}' blocked correctly")
                        sys.exit(0)
                    else:
                        print("UNEXPECTED ERROR: " + str(error))
                        sys.exit(1)
            """)
            
            returncode, stdout, stderr = self.run_python_with_env(test_code)
            
            if returncode != 0 or f"SUCCESS: Pattern '{pattern}' blocked correctly" not in stdout:
                self.failed_tests.append(f"❌ Pattern '{pattern}' not blocked correctly: stdout={stdout}, stderr={stderr}")
                return False
        
        self.test_results.append("✅ All contaminated patterns blocked correctly")
        return True
    
    def test_production_config_defaults(self):
        """Test that production configuration has correct defaults."""
        print("Testing production configuration defaults...")
        
        config_file = Path("configs/production_environment.yaml")
        if not config_file.exists():
            self.failed_tests.append("❌ Production config file does not exist")
            return False
        
        config_content = config_file.read_text()
        
        # Check for required security settings
        required_settings = [
            "allow_simulators: false",
            "ALLOW_SIMULATORS: \"false\"",
            "contamination_killswitch",
            "enforce_strict_validation: true"
        ]
        
        for setting in required_settings:
            if setting not in config_content:
                self.failed_tests.append(f"❌ Missing required setting: {setting}")
                return False
        
        self.test_results.append("✅ Production config has correct defaults")
        return True
    
    def run_all_tests(self):
        """Run all kill-switch tests."""
        print("🔒 Running Contamination Kill-Switch Test Suite\n")
        
        tests = [
            self.test_killswitch_blocks_contaminated_imports,
            self.test_killswitch_allows_legitimate_imports,
            self.test_allow_simulators_bypass,
            self.test_pytest_context_bypass,
            self.test_killswitch_status_query,
            self.test_multiple_contaminated_patterns,
            self.test_production_config_defaults,
        ]
        
        passed = 0
        total = len(tests)
        
        for test in tests:
            try:
                if test():
                    passed += 1
                print()  # Add spacing between tests
            except Exception as e:
                self.failed_tests.append(f"❌ Test {test.__name__} crashed: {e}")
                print(f"Test {test.__name__} crashed: {e}\n")
        
        # Print summary
        print("=" * 60)
        print(f"KILL-SWITCH TEST SUMMARY: {passed}/{total} tests passed")
        print("=" * 60)
        
        if self.test_results:
            print("\nPASSED TESTS:")
            for result in self.test_results:
                print(f"  {result}")
        
        if self.failed_tests:
            print("\nFAILED TESTS:")
            for failure in self.failed_tests:
                print(f"  {failure}")
            
        print(f"\n🔒 Kill-switch system: {'OPERATIONAL' if passed == total else 'NEEDS ATTENTION'}")
        
        return passed == total


if __name__ == "__main__":
    tester = ContaminationKillSwitchTester()
    success = tester.run_all_tests()
    sys.exit(0 if success else 1)