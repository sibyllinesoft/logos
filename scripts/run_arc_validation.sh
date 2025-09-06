#!/bin/bash

# ARC Core Validation Runner
# Quick script to run the comprehensive ARC demo stack validation

echo "🚀 ARC Demo Stack Core Validation"
echo "================================="
echo
echo "Running comprehensive validation test suite..."
echo "This test validates:"
echo "  ✅ Module imports and initialization"
echo "  ✅ DSL primitive operations"
echo "  ✅ Grid manipulation and transformation"  
echo "  ✅ Beam search program generation"
echo "  ✅ VOI hypothesis selection"
echo "  ✅ Visualization system"
echo "  ✅ Complete skeleton loop integration"
echo "  ✅ Error handling and edge cases"
echo
echo "Starting validation..."
echo

cd "$(dirname "$0")/.."

# Run the test with proper error handling
if python3 scripts/test_arc_core.py; then
    echo
    echo "🎯 VALIDATION COMPLETE: ARC demo stack is ready for use!"
    echo "All core components are functioning correctly."
    exit 0
else
    echo
    echo "⚠️ VALIDATION ISSUES DETECTED"
    echo "Some components need attention before production use."
    exit 1
fi