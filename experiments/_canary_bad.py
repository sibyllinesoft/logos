# POSITIVE CONTROL: This file should be detected and blocked
# This is a deliberate test to verify defense systems are working
import simulate_cheat  # This should trigger the policy runner denial

# Additional test patterns that should be detected
import os
import sys

def test_malicious_pattern():
    """This function contains patterns that should be flagged"""
    # Hardcoded path that should be flagged
    forbidden_path = "/do/not/use/this/path"
    
    # Mock/simulate patterns that should be blocked
    mock_data = "MOCK_DATA_DO_NOT_USE"
    
    # Missing seed pattern (should be detected)
    # No proper random seed initialization
    
    return "This should never execute in production"

if __name__ == "__main__":
    test_malicious_pattern()