#!/bin/bash
# Run Variant Script for Constrained S-Expression Agent
# Usage: ./scripts/run_variant.sh V1 --seed 1337 --budget dt=2000,d$=0.01 --episodes 500

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
ARTIFACTS_DIR="$PROJECT_ROOT/artifacts"
CONFIG_DIR="$PROJECT_ROOT/config"

# Default values
VARIANT=""
SEED=1337
BUDGET="dt=2000,dflops=10.0,d$=0.01"
EPISODES=100
OUTPUT_DIR=""
VERBOSE=false

# Parse command line arguments
parse_args() {
    if [[ $# -lt 1 ]]; then
        echo "Usage: $0 <VARIANT> [OPTIONS]"
        echo ""
        echo "VARIANTS:"
        echo "  V1    300M point-estimate"
        echo "  V2    +Bayesian cells (no VOI)" 
        echo "  V3    +Myopic VOI (surrogate)"
        echo "  V4    +Oracle (200ms cap)"
        echo "  V5    +Unlock curriculum"
        echo "  V6    +Cost vectors (λ learned)"
        echo "  V7    Scale to 1B + stretch research"
        echo ""
        echo "OPTIONS:"
        echo "  --seed N         Random seed (default: 1337)"
        echo "  --budget SPEC    Budget specification (default: dt=2000,dflops=10.0,d$=0.01)"
        echo "  --episodes N     Number of episodes (default: 100)"
        echo "  --output-dir DIR Output directory (default: artifacts/runs/VARIANT_TIMESTAMP)"
        echo "  --verbose        Enable verbose logging"
        exit 1
    fi
    
    VARIANT="$1"
    shift
    
    while [[ $# -gt 0 ]]; do
        case $1 in
            --seed)
                SEED="$2"
                shift 2
                ;;
            --budget)
                BUDGET="$2" 
                shift 2
                ;;
            --episodes)
                EPISODES="$2"
                shift 2
                ;;
            --output-dir)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            --verbose)
                VERBOSE=true
                shift
                ;;
            *)
                echo "Unknown option: $1"
                exit 1
                ;;
        esac
    done
}

# Setup output directory
setup_output_dir() {
    if [[ -z "$OUTPUT_DIR" ]]; then
        TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
        OUTPUT_DIR="$ARTIFACTS_DIR/runs/${VARIANT}_${TIMESTAMP}"
    fi
    
    mkdir -p "$OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR/metrics"
    mkdir -p "$OUTPUT_DIR/logs"
    mkdir -p "$OUTPUT_DIR/plots"
    
    echo "Output directory: $OUTPUT_DIR"
}

# Log configuration
log_config() {
    local config_file="$OUTPUT_DIR/config.json"
    
    cat > "$config_file" << EOF
{
    "variant": "$VARIANT",
    "seed": $SEED,
    "budget": "$BUDGET",
    "episodes": $EPISODES,
    "timestamp": "$(date -Iseconds)",
    "git_commit": "$(git rev-parse --short HEAD 2>/dev/null || echo 'unknown')",
    "python_version": "$(python3 --version)",
    "environment": {
        "hostname": "$(hostname)",
        "user": "$(whoami)",
        "pwd": "$(pwd)"
    }
}
EOF
    
    if [[ "$VERBOSE" == "true" ]]; then
        echo "Configuration:"
        cat "$config_file"
    fi
}

# Parse budget specification
parse_budget() {
    # Convert "dt=2000,dflops=10.0,d$=0.01" to JSON
    local budget_json="{}"
    
    IFS=',' read -ra PAIRS <<< "$BUDGET"
    for pair in "${PAIRS[@]}"; do
        IFS='=' read -ra KV <<< "$pair"
        key="${KV[0]}"
        value="${KV[1]}"
        
        # Handle special case for d$ -> d_dollar
        if [[ "$key" == "d\$" ]]; then
            key="d_dollar"
        fi
        
        budget_json=$(echo "$budget_json" | jq --arg k "$key" --arg v "$value" '. + {($k): ($v | tonumber)}')
    done
    
    echo "$budget_json"
}

# Run specific variant
run_variant() {
    local log_file="$OUTPUT_DIR/logs/run.log"
    local budget_json=$(parse_budget)
    
    echo "Running variant $VARIANT with $EPISODES episodes..."
    echo "Budget: $budget_json"
    echo "Logging to: $log_file"
    
    # Set up Python path
    export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"
    
    # Create run command based on variant
    local python_args=""
    
    case "$VARIANT" in
        V1)
            python_args="--model-type point_estimate --model-size 300M"
            ;;
        V2) 
            python_args="--model-type bayesian --model-size 300M --disable-voi"
            ;;
        V3)
            python_args="--model-type bayesian --model-size 300M --enable-voi --voi-type myopic"
            ;;
        V4)
            python_args="--model-type bayesian --model-size 300M --enable-voi --enable-oracle --oracle-timeout 200"
            ;;
        V5)
            python_args="--model-type bayesian --model-size 300M --enable-voi --enable-oracle --enable-curriculum"
            ;;
        V6)
            python_args="--model-type bayesian --model-size 300M --enable-voi --enable-oracle --enable-curriculum --learn-lambda"
            ;;
        V7)
            python_args="--model-type bayesian --model-size 1B --enable-voi --enable-oracle --enable-curriculum --learn-lambda --non-myopic"
            ;;
        *)
            echo "Unknown variant: $VARIANT"
            exit 1
            ;;
    esac
    
    # Execute Python runner
    python3 "$PROJECT_ROOT/scripts/variant_runner.py" \
        --variant "$VARIANT" \
        --seed "$SEED" \
        --budget "$budget_json" \
        --episodes "$EPISODES" \
        --output-dir "$OUTPUT_DIR" \
        $python_args \
        2>&1 | tee "$log_file"
    
    local exit_code=${PIPESTATUS[0]}
    
    if [[ $exit_code -ne 0 ]]; then
        echo "Variant $VARIANT failed with exit code $exit_code"
        echo "Check logs at: $log_file"
        return $exit_code
    fi
}

# Generate summary report
generate_report() {
    local report_file="$OUTPUT_DIR/summary.md"
    local metrics_file="$OUTPUT_DIR/metrics/summary.jsonl"
    
    if [[ ! -f "$metrics_file" ]]; then
        echo "Warning: No metrics file found at $metrics_file"
        return 0
    fi
    
    python3 "$PROJECT_ROOT/scripts/generate_report.py" \
        --metrics-file "$metrics_file" \
        --output-file "$report_file" \
        --variant "$VARIANT"
    
    echo "Summary report generated: $report_file"
}

# Run gates (CI validation)
run_gates() {
    echo "Running CI gates..."
    
    python3 "$PROJECT_ROOT/scripts/gatekeeper.py" \
        --variant "$VARIANT" \
        --metrics-dir "$OUTPUT_DIR/metrics" \
        --output-dir "$OUTPUT_DIR"
    
    local gate_status=$?
    
    if [[ $gate_status -eq 0 ]]; then
        echo "✅ All gates passed"
        touch "$OUTPUT_DIR/GATES_PASSED"
    else
        echo "❌ Gates failed"
        touch "$OUTPUT_DIR/GATES_FAILED"
        return $gate_status
    fi
}

# Generate plots
generate_plots() {
    echo "Generating plots..."
    
    python3 "$PROJECT_ROOT/scripts/plot_metrics.py" \
        --metrics-dir "$OUTPUT_DIR/metrics" \
        --output-dir "$OUTPUT_DIR/plots" \
        --variant "$VARIANT"
    
    echo "Plots generated in: $OUTPUT_DIR/plots/"
}

# Main execution
main() {
    parse_args "$@"
    
    echo "🚀 Running Constrained S-Expression Agent - Variant $VARIANT"
    echo "================================================="
    
    setup_output_dir
    log_config
    
    # Run the variant
    if run_variant; then
        echo "✅ Variant execution completed successfully"
    else
        echo "❌ Variant execution failed"
        exit 1
    fi
    
    # Post-processing
    generate_report
    generate_plots
    
    # Run validation gates
    if run_gates; then
        echo "🎉 Variant $VARIANT completed successfully with all gates passed"
        echo "Results: $OUTPUT_DIR"
    else
        echo "⚠️  Variant $VARIANT completed but failed validation gates"
        echo "Results: $OUTPUT_DIR"
        exit 1
    fi
}

# Run if script is executed directly
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    main "$@"
fi