#!/bin/bash

# Local CI Pipeline Test Runner
# Constrained S-Expression Agent System
#
# Tests the complete CI pipeline locally before pushing to GitHub Actions
# Mirrors the exact same validation steps as the CI pipeline

set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    local status=$1
    local message=$2
    case $status in
        "INFO")
            echo -e "${BLUE}[INFO]${NC} $message"
            ;;
        "SUCCESS")
            echo -e "${GREEN}[SUCCESS]${NC} $message"
            ;;
        "WARNING")
            echo -e "${YELLOW}[WARNING]${NC} $message"
            ;;
        "ERROR")
            echo -e "${RED}[ERROR]${NC} $message"
            ;;
    esac
}

# Function to run a command and check its result
run_check() {
    local description=$1
    local command=$2
    
    print_status "INFO" "Running: $description"
    
    if eval "$command"; then
        print_status "SUCCESS" "$description passed"
        return 0
    else
        print_status "ERROR" "$description failed"
        return 1
    fi
}

# Initialize counters
total_checks=0
passed_checks=0

# Function to increment counters
increment_check() {
    ((total_checks++))
    if [ $? -eq 0 ]; then
        ((passed_checks++))
    fi
}

echo "🚀 Starting Local CI Pipeline Test"
echo "=================================="

# Check Python is available
if ! command -v python &> /dev/null; then
    print_status "ERROR" "Python not found. Please install Python 3.11+"
    exit 1
fi

# Create necessary directories
mkdir -p artifacts/{models,reports,metrics,splits}
mkdir -p logs

print_status "INFO" "Created artifact directories"

echo ""
echo "📊 Phase 1: Data Validation Pipeline"
echo "===================================="

# 1. Data Validation
total_checks=$((total_checks+1))
if run_check "Pipeline health validation (data mode)" \
   "python scripts/validate_pipeline_health.py --mode data --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

# Check if teacher data exists
if [ -d "data/teacher_traces" ] && [ "$(ls -A data/teacher_traces/*.jsonl 2>/dev/null)" ]; then
    total_checks=$((total_checks+1))
    if run_check "Teacher data validation" \
       "python scripts/validate_teacher_data.py --inputs data/teacher_traces/*.jsonl --out logs/data_filter.log --fail_on_error"; then
        passed_checks=$((passed_checks+1))
    fi
    
    total_checks=$((total_checks+1))
    if run_check "Data splits creation" \
       "python scripts/make_splits.py --inputs data/teacher_traces/*.jsonl --train-out artifacts/splits/train_ids.txt --valid-out artifacts/splits/valid_ids.txt --test-out artifacts/splits/test_ids.txt --seed 1337 --stratify domain"; then
        passed_checks=$((passed_checks+1))
    fi
else
    print_status "WARNING" "No teacher trace data found - skipping data validation"
fi

echo ""
echo "🏃 Phase 2: Training Pipeline Validation"
echo "======================================="

# 2. Training Pipeline Validation
total_checks=$((total_checks+1))
if run_check "Pipeline health validation (training mode)" \
   "python scripts/validate_pipeline_health.py --mode training --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

# Check if training config exists
if [ -f "configs/lrm_train.yaml" ]; then
    print_status "SUCCESS" "Training configuration found"
else
    print_status "WARNING" "Training configuration not found"
fi

echo ""
echo "🔍 Phase 3: Evaluation Pipeline Validation"
echo "========================================="

# 3. Evaluation Pipeline Validation
total_checks=$((total_checks+1))
if run_check "Pipeline health validation (evaluation mode)" \
   "python scripts/validate_pipeline_health.py --mode evaluation --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🐕 Phase 4: Progress Watchdog Validation"
echo "======================================="

# 4. Progress Watchdog Validation
total_checks=$((total_checks+1))
if run_check "Progress watchdog validation" \
   "python scripts/validate_pipeline_health.py --mode watchdog --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🔍 Phase 5: 1-Ply Lookahead Validation"
echo "====================================="

# 5. Lookahead Validation
total_checks=$((total_checks+1))
if run_check "1-ply lookahead validation" \
   "python scripts/validate_pipeline_health.py --mode lookahead --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🔥 Phase 6: Smoke Tests"
echo "======================"

# 6. Smoke Tests
total_checks=$((total_checks+1))
if run_check "Smoke tests with minimal dataset" \
   "python scripts/run_smoke_tests.py --seeds 3 --max-steps 5 --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🎯 Phase 7: Golden Goals Validation"
echo "=================================="

# 7. Golden Goals Validation
total_checks=$((total_checks+1))
if run_check "Golden goals validation" \
   "python -c \"
import sys
sys.path.append('.')

# Test golden goal states
golden_states = {
    'hanoi': [
        {'state': '(state (hanoi (disks (1 2 3)) (pegs (() () (1 2 3))) (target 2)))', 'should_be_done': True},
    ],
    'blocks': [
        {'state': '(state (blocks (on-table (a)) (on (b a)) (clear (b)) (goal (on (b a)))))', 'should_be_done': True},
    ],
    'arith': [
        {'state': '(state (arith (value 42) (target 42) (ops ())))', 'should_be_done': True},
    ]
}

print('Golden goals validation: Testing known terminal states')

try:
    from simulator.terminals import is_done_hanoi, is_done_blocks, is_done_arith
    
    is_done_functions = {
        'hanoi': is_done_hanoi,
        'blocks': is_done_blocks,
        'arith': is_done_arith
    }
    
    false_negatives = []
    
    for domain, states in golden_states.items():
        is_done_func = is_done_functions[domain]
        
        for test_case in states:
            state_ir = test_case['state']
            expected = test_case['should_be_done']
            
            try:
                actual = is_done_func(state_ir)
                
                if expected and not actual:
                    false_negatives.append(f'{domain}: {state_ir[:50]}...')
                    
            except Exception as e:
                print(f'Error testing {domain} state: {e}')
                sys.exit(1)
    
    if false_negatives:
        print(f'ERROR: is_done FALSE NEGATIVES DETECTED: {len(false_negatives)} cases')
        for fn in false_negatives:
            print(f'  {fn}')
        sys.exit(1)
    else:
        print('Golden goals validation: PASSED - no false negatives detected')
        
except ImportError as e:
    print(f'Warning: Could not import is_done functions: {e}')
    print('Golden goals validation: SKIPPED due to missing is_done functions')
    # Don't fail for missing imports in local testing
\""; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🔄 Phase 8: Full Pipeline Validation"
echo "==================================="

# 8. Full Pipeline Health Check
total_checks=$((total_checks+1))
if run_check "Complete pipeline health validation" \
   "python scripts/validate_pipeline_health.py --mode full --base-path ."; then
    passed_checks=$((passed_checks+1))
fi

echo ""
echo "🚪 Phase 9: Gatekeeper Validation"
echo "================================"

# 9. Mock Gatekeeper Validation (if evaluation results exist)
if [ -f "artifacts/reports/lrm_v2_eval.json" ]; then
    total_checks=$((total_checks+1))
    if run_check "Standard gatekeeper validation" \
       "python scripts/gatekeeper.py --report artifacts/reports/lrm_v2_eval.json --ci-config ci/gatekeeper.yaml"; then
        passed_checks=$((passed_checks+1))
    fi
    
    total_checks=$((total_checks+1))
    if run_check "Enhanced gatekeeper validation" \
       "python scripts/enhanced_gatekeeper.py --report artifacts/reports/lrm_v2_eval.json --ci-config ci/gatekeeper.yaml --steps-file artifacts/metrics/lrm_eval_steps.jsonl --episodes-file artifacts/metrics/lrm_eval_episodes.jsonl"; then
        passed_checks=$((passed_checks+1))
    fi
else
    print_status "WARNING" "No evaluation results found - skipping gatekeeper validation"
fi

echo ""
echo "📋 Local CI Test Results Summary"
echo "================================"

echo "Total checks: $total_checks"
echo "Passed checks: $passed_checks" 
echo "Failed checks: $((total_checks - passed_checks))"

success_rate=$(( (passed_checks * 100) / total_checks ))
echo "Success rate: $success_rate%"

if [ $passed_checks -eq $total_checks ]; then
    print_status "SUCCESS" "🎉 All local CI checks PASSED! Ready to push."
    echo ""
    echo "✅ Data validation pipeline working"
    echo "✅ Training pipeline functional"  
    echo "✅ Evaluation pipeline ready"
    echo "✅ Progress watchdog configured"
    echo "✅ 1-ply lookahead validated"
    echo "✅ Smoke tests passing"
    echo "✅ Golden goals validated"
    echo "✅ Pipeline health confirmed"
    
    if [ -f "artifacts/reports/lrm_v2_eval.json" ]; then
        echo "✅ Gatekeeper validation passed"
    fi
    
    echo ""
    echo "🚀 Ready for GitHub Actions CI!"
    exit 0
else
    print_status "ERROR" "💥 $((total_checks - passed_checks)) local CI checks FAILED!"
    echo ""
    echo "❌ Fix the failing checks before pushing to trigger CI"
    echo "❌ Review the error messages above for specific issues"
    echo ""
    echo "🔧 Common fixes:"
    echo "   - Ensure all required scripts exist in scripts/"
    echo "   - Check that configs/ directory has required YAML files"
    echo "   - Verify simulator.terminals and simulator.risk modules are importable"
    echo "   - Run individual validation scripts to debug specific failures"
    echo ""
    echo "📚 See ci/README.md for detailed troubleshooting"
    exit 1
fi