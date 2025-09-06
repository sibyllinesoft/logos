#!/bin/bash
"""
Contamination Protocol Step 6: Provenance Graph & Classification

This script executes the complete provenance analysis for the contamination protocol,
building comprehensive dependency graphs and classifying all artifacts.
"""

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="${REPO_ROOT}/artifacts/contamination/step6_provenance"
DENYLIST_PATH="${SCRIPT_DIR}/contamination_denylist.txt"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo_header() {
    echo -e "\n${BLUE}===========================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}===========================================${NC}\n"
}

echo_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

echo_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

echo_error() {
    echo -e "${RED}✗ $1${NC}"
}

echo_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

# Function to check dependencies
check_dependencies() {
    echo_header "Checking Dependencies"
    
    local missing_deps=()
    
    # Check Python 3
    if ! command -v python3 &> /dev/null; then
        missing_deps+=("python3")
    fi
    
    # Check required Python packages
    local required_packages=("networkx" "matplotlib" "numpy" "pyyaml")
    for package in "${required_packages[@]}"; do
        if ! python3 -c "import ${package}" &> /dev/null; then
            missing_deps+=("python3-${package}")
        fi
    done
    
    if [ ${#missing_deps[@]} -eq 0 ]; then
        echo_success "All dependencies are satisfied"
        return 0
    else
        echo_error "Missing dependencies: ${missing_deps[*]}"
        echo_info "Install missing packages with:"
        echo "  pip install ${missing_deps[*]}"
        return 1
    fi
}

# Function to run tests
run_tests() {
    echo_header "Running Validation Tests"
    
    cd "$REPO_ROOT"
    
    if python3 tools/test_provenance_build.py; then
        echo_success "All validation tests passed"
        return 0
    else
        echo_error "Validation tests failed"
        return 1
    fi
}

# Function to run provenance analysis
run_provenance_analysis() {
    echo_header "Running Provenance Analysis"
    
    cd "$REPO_ROOT"
    
    # Ensure output directory exists
    mkdir -p "$OUTPUT_DIR"
    
    echo_info "Repository root: $REPO_ROOT"
    echo_info "Output directory: $OUTPUT_DIR"
    echo_info "Denylist: $DENYLIST_PATH"
    
    # Run the analysis
    if python3 tools/provenance_build.py \
        --repo-root "$REPO_ROOT" \
        --output-dir "$OUTPUT_DIR" \
        --denylist "$DENYLIST_PATH" \
        --max-viz-nodes 200; then
        echo_success "Provenance analysis completed successfully"
        return 0
    else
        echo_error "Provenance analysis failed"
        return 1
    fi
}

# Function to display results summary
show_results_summary() {
    echo_header "Analysis Results Summary"
    
    local summary_file="$OUTPUT_DIR/classification_summary.json"
    
    if [ -f "$summary_file" ]; then
        # Parse JSON results (simple extraction)
        local total=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['total_artifacts'])" 2>/dev/null || echo "N/A")
        local tainted=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['classification_counts']['tainted'])" 2>/dev/null || echo "N/A")
        local unknown=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['classification_counts']['unknown'])" 2>/dev/null || echo "N/A")
        local clean=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['classification_counts']['clean'])" 2>/dev/null || echo "N/A")
        local nodes=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['graph_stats']['nodes'])" 2>/dev/null || echo "N/A")
        local edges=$(python3 -c "import json; data=json.load(open('$summary_file')); print(data['graph_stats']['edges'])" 2>/dev/null || echo "N/A")
        
        echo_info "Total artifacts analyzed: $total"
        echo_info "Provenance graph: $nodes nodes, $edges edges"
        echo
        echo_success "Clean artifacts: $clean"
        echo_warning "Unknown artifacts: $unknown" 
        echo_error "Tainted artifacts: $tainted"
        echo
        
        # Show file locations
        echo_info "Detailed results:"
        echo "  • Tainted artifacts: $OUTPUT_DIR/tainted_artifacts.csv"
        echo "  • Unknown artifacts: $OUTPUT_DIR/unknown_artifacts.csv"
        echo "  • Clean artifacts: $OUTPUT_DIR/clean_artifacts.csv"
        echo "  • Full summary: $OUTPUT_DIR/classification_summary.json"
        echo "  • Graph visualization: $OUTPUT_DIR/provenance_graph.png"
        
    else
        echo_error "Summary file not found: $summary_file"
        return 1
    fi
}

# Function to show next steps
show_next_steps() {
    echo_header "Next Steps - Contamination Protocol"
    
    echo_info "Step 6 (Provenance Analysis) is now complete."
    echo
    echo "Recommended actions based on results:"
    echo
    echo "1. ${YELLOW}Review Tainted Artifacts${NC}"
    echo "   • Examine tainted_artifacts.csv for contamination sources"
    echo "   • Identify root causes of contamination"
    echo "   • Plan remediation strategy"
    echo
    echo "2. ${YELLOW}Address Unknown Artifacts${NC}"
    echo "   • Review unknown_artifacts.csv for lineage gaps"
    echo "   • Investigate missing dependencies"
    echo "   • Either validate as clean or mark as tainted"
    echo
    echo "3. ${YELLOW}Use Clean Artifacts${NC}"
    echo "   • Clean artifacts in clean_artifacts.csv are safe for rebuild"
    echo "   • Use as foundation for system reconstruction"
    echo "   • Maintain clean lineage going forward"
    echo
    echo "4. ${YELLOW}Continue Protocol${NC}"
    echo "   • Proceed to Step 7: Targeted remediation"
    echo "   • Use classification results to guide cleanup efforts"
    echo "   • Implement controls to prevent re-contamination"
}

# Main execution
main() {
    echo_header "Contamination Protocol Step 6: Provenance Graph & Classification"
    
    local run_tests_flag=true
    local help_flag=false
    
    # Parse command line arguments
    while [[ $# -gt 0 ]]; do
        case $1 in
            --skip-tests)
                run_tests_flag=false
                shift
                ;;
            --help|-h)
                help_flag=true
                shift
                ;;
            *)
                echo_error "Unknown option: $1"
                help_flag=true
                break
                ;;
        esac
    done
    
    if [ "$help_flag" = true ]; then
        echo "Usage: $0 [OPTIONS]"
        echo
        echo "Options:"
        echo "  --skip-tests    Skip validation tests (faster execution)"
        echo "  --help, -h      Show this help message"
        echo
        echo "This script implements Step 6 of the contamination protocol:"
        echo "  • Discovers all artifacts in repository"
        echo "  • Builds comprehensive provenance graph"
        echo "  • Classifies artifacts as tainted, unknown, or clean"
        echo "  • Exports results to CSV files for further analysis"
        exit 0
    fi
    
    # Execute the pipeline
    local success=true
    
    # Step 1: Check dependencies
    if ! check_dependencies; then
        success=false
    fi
    
    # Step 2: Run tests (optional)
    if [ "$success" = true ] && [ "$run_tests_flag" = true ]; then
        if ! run_tests; then
            echo_warning "Tests failed, but continuing with analysis..."
        fi
    fi
    
    # Step 3: Run provenance analysis
    if [ "$success" = true ]; then
        if ! run_provenance_analysis; then
            success=false
        fi
    fi
    
    # Step 4: Show results
    if [ "$success" = true ]; then
        show_results_summary
        show_next_steps
    fi
    
    # Final status
    echo_header "Execution Complete"
    if [ "$success" = true ]; then
        echo_success "Step 6 completed successfully!"
        echo_info "Results available in: $OUTPUT_DIR"
        exit 0
    else
        echo_error "Step 6 failed - check errors above"
        exit 1
    fi
}

# Run main function with all arguments
main "$@"