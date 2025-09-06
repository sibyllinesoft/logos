#!/bin/bash
# Demo Reliability Check Script
# Quick pre-demo validation script for the comprehensive testing framework

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
PYTHON_RUNNER="$SCRIPT_DIR/run_pre_demo_tests.py"
CONFIG_FILE="$PROJECT_ROOT/configs/pre_demo_test_config.yaml"
ARTIFACTS_DIR="$PROJECT_ROOT/artifacts/demo_reliability_check"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging
LOG_FILE="$ARTIFACTS_DIR/demo_reliability_check.log"

# Function to print colored output
print_status() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

print_header() {
    echo ""
    echo "=================================================================="
    echo "🧪 DEMO RELIABILITY CHECK"
    echo "   Pre-Demo System Validation"
    echo "=================================================================="
    echo ""
}

check_dependencies() {
    print_status $BLUE "🔍 Checking dependencies..."
    
    # Check Python
    if ! command -v python3 &> /dev/null; then
        print_status $RED "❌ Python 3 not found"
        exit 1
    fi
    
    # Check required Python packages
    if ! python3 -c "import asyncio, json, pathlib" &> /dev/null; then
        print_status $RED "❌ Required Python packages not available"
        exit 1
    fi
    
    print_status $GREEN "✅ Dependencies check passed"
}

setup_environment() {
    print_status $BLUE "🔧 Setting up test environment..."
    
    # Create artifacts directory
    mkdir -p "$ARTIFACTS_DIR"
    
    # Initialize log file
    echo "Demo Reliability Check - $(date)" > "$LOG_FILE"
    
    # Set Python path
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    
    print_status $GREEN "✅ Environment setup complete"
}

run_quick_validation() {
    print_status $BLUE "⚡ Running quick system validation..."
    
    # Run basic system checks
    if python3 -c "
import sys
sys.path.append('$PROJECT_ROOT')
try:
    from testing.determinism_reliability_framework import get_test_runner
    runner = get_test_runner()
    print('✅ Test framework loaded successfully')
except Exception as e:
    print(f'❌ Test framework load failed: {e}')
    sys.exit(1)
" 2>> "$LOG_FILE"; then
        print_status $GREEN "✅ Framework validation passed"
    else
        print_status $RED "❌ Framework validation failed"
        return 1
    fi
}

run_comprehensive_tests() {
    print_status $BLUE "🚀 Running comprehensive pre-demo tests..."
    
    local start_time=$(date +%s)
    
    # Run the full test suite
    if python3 "$PYTHON_RUNNER" \
        --config "$CONFIG_FILE" \
        --artifacts-dir "$ARTIFACTS_DIR" \
        --log-file "$LOG_FILE" \
        --timeout 300; then
        
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        
        print_status $GREEN "✅ All tests completed successfully in ${duration}s"
        return 0
    else
        local exit_code=$?
        local end_time=$(date +%s)
        local duration=$((end_time - start_time))
        
        case $exit_code in
            1)
                print_status $YELLOW "⚠️ Tests completed with non-critical failures (${duration}s)"
                print_status $YELLOW "   Demo possible but with increased risk"
                ;;
            2)
                print_status $RED "❌ Critical failures detected (${duration}s)"
                print_status $RED "   Demo is BLOCKED until issues are resolved"
                ;;
            3)
                print_status $RED "❌ Tests timed out (${duration}s)"
                print_status $RED "   System may be unresponsive"
                ;;
            *)
                print_status $RED "❌ Test execution failed with code $exit_code (${duration}s)"
                ;;
        esac
        
        return $exit_code
    fi
}

run_specific_test() {
    local test_name=$1
    print_status $BLUE "🔍 Running specific test: $test_name"
    
    python3 "$PYTHON_RUNNER" \
        --test "$test_name" \
        --config "$CONFIG_FILE" \
        --artifacts-dir "$ARTIFACTS_DIR" \
        --log-file "$LOG_FILE" \
        --verbose
}

show_summary() {
    local exit_code=$1
    
    echo ""
    echo "=================================================================="
    
    if [ $exit_code -eq 0 ]; then
        print_status $GREEN "🎉 DEMO RELIABILITY CHECK PASSED"
        print_status $GREEN "   System is ready for live demonstration"
        echo ""
        print_status $BLUE "Next steps:"
        echo "   1. Review detailed reports in: $ARTIFACTS_DIR"
        echo "   2. Ensure demo environment matches test conditions"
        echo "   3. Run final check 30 minutes before demo"
        
    elif [ $exit_code -eq 1 ]; then
        print_status $YELLOW "⚠️ DEMO RELIABILITY CHECK PASSED WITH WARNINGS"
        print_status $YELLOW "   System is functional but has non-critical issues"
        echo ""
        print_status $BLUE "Recommended actions:"
        echo "   1. Review failed tests in: $ARTIFACTS_DIR"
        echo "   2. Assess risk tolerance for demo"
        echo "   3. Prepare contingency plans"
        
    elif [ $exit_code -eq 2 ]; then
        print_status $RED "🚨 DEMO RELIABILITY CHECK FAILED"
        print_status $RED "   CRITICAL ISSUES DETECTED - DEMO IS BLOCKED"
        echo ""
        print_status $BLUE "Required actions:"
        echo "   1. Address critical failures immediately"
        echo "   2. Re-run tests after fixes"
        echo "   3. DO NOT proceed with demo until resolved"
        
    else
        print_status $RED "💥 DEMO RELIABILITY CHECK ERROR"
        print_status $RED "   Test execution encountered errors"
        echo ""
        print_status $BLUE "Debug actions:"
        echo "   1. Check log file: $LOG_FILE"
        echo "   2. Verify system dependencies"
        echo "   3. Contact development team if issues persist"
    fi
    
    echo ""
    echo "📁 Detailed results: $ARTIFACTS_DIR"
    echo "📄 Execution log: $LOG_FILE"
    echo "=================================================================="
}

# Main execution
main() {
    print_header
    
    # Parse command line arguments
    local mode="full"
    local specific_test=""
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --quick|-q)
                mode="quick"
                shift
                ;;
            --test|-t)
                mode="specific"
                specific_test="$2"
                shift 2
                ;;
            --help|-h)
                echo "Usage: $0 [OPTIONS]"
                echo ""
                echo "Options:"
                echo "  --quick, -q           Run quick validation only"
                echo "  --test TEST, -t TEST  Run specific test only"
                echo "  --help, -h            Show this help message"
                echo ""
                echo "Available tests: trace_replay, kill_switch, calibrator, invariance_gate"
                exit 0
                ;;
            *)
                echo "Unknown option: $1"
                echo "Use --help for usage information"
                exit 1
                ;;
        esac
    done
    
    # Execute based on mode
    local exit_code=0
    
    check_dependencies
    setup_environment
    
    case $mode in
        quick)
            run_quick_validation || exit_code=$?
            ;;
        specific)
            if [[ -z "$specific_test" ]]; then
                print_status $RED "❌ No test specified"
                exit 1
            fi
            run_specific_test "$specific_test" || exit_code=$?
            ;;
        full)
            run_quick_validation || exit_code=$?
            if [ $exit_code -eq 0 ]; then
                run_comprehensive_tests || exit_code=$?
            fi
            ;;
    esac
    
    show_summary $exit_code
    exit $exit_code
}

# Handle interrupts gracefully
trap 'echo ""; print_status $YELLOW "⚠️ Demo reliability check interrupted"; exit 130' INT TERM

# Run main function
main "$@"