#!/usr/bin/env python3
"""
Quick runner for CRM Integration Tests
Validates games-CRM integration before proceeding to L32 experimental matrix
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def main():
    """Run CRM integration tests"""
    print("=" * 80)
    print("GAMES-CRM INTEGRATION TEST RUNNER")
    print("=" * 80)
    print("Testing TODO.md A8 requirements:")
    print("✓ Smoke test each game for 50 steps with CRM enabled")
    print("✓ Assert at least one (collapse) and one (expand) occurred")
    print("✓ Assert zero dominance violations")
    print("✓ Assert ledger lines were written")
    print("=" * 80)

    try:
        # Import and run comprehensive tests
        from tests.test_games_crm_integration import CRMIntegrationTester

        # Create tester
        tester = CRMIntegrationTester()

        # Run comprehensive tests
        success = tester.run_comprehensive_tests()

        if success:
            print("\n🎉 SUCCESS: All CRM integration tests passed!")
            print("\nNext steps:")
            print(
                "1. Run L32 offline experimental matrix: python scripts/v9_run_matrix.py"
            )
            print("2. Generate validation report: python scripts/v9_report.py")
            print("3. Run gatekeeper: python scripts/gatekeeper_v9.py")
            return 0
        else:
            print("\n❌ FAILURE: Some CRM integration tests failed!")
            print(
                "\nFix integration issues before proceeding to experimental validation."
            )
            return 1

    except Exception as e:
        print(f"\n💥 ERROR: Test runner failed: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
