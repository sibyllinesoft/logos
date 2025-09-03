#!/bin/bash
set -euo pipefail

# Enhanced Canary Deployment Script for V7/V8 Research Programs
#
# Automates the complete canary deployment lifecycle:
# - Environment setup and validation
# - Service deployment with health checks
# - Canary monitoring initiation
# - Automated promotion/rollback
# - Post-deployment analysis
#
# Usage:
#   ./scripts/deploy_canary.sh --config configs/canary_v7v8.yaml --env production

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Script configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
LOG_DIR="${PROJECT_ROOT}/artifacts/canary_logs"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# Default values
CONFIG_FILE=""
ENVIRONMENT=""
DRY_RUN=false
SKIP_TESTS=false
AUTO_PROMOTE=false
MAX_RUNTIME_HOURS=8

# Logging functions
log() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')] ✅${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] ⚠️${NC} $1"
}

log_error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ❌${NC} $1"
}

# Cleanup function
cleanup() {
    local exit_code=$?
    log "Performing cleanup..."
    
    # Stop background processes
    if [[ -n "${CANARY_PID:-}" ]]; then
        log "Stopping canary controller (PID: $CANARY_PID)"
        kill "$CANARY_PID" 2>/dev/null || true
        wait "$CANARY_PID" 2>/dev/null || true
    fi
    
    if [[ -n "${DASHBOARD_PID:-}" ]]; then
        log "Stopping dashboard (PID: $DASHBOARD_PID)"
        kill "$DASHBOARD_PID" 2>/dev/null || true
        wait "$DASHBOARD_PID" 2>/dev/null || true
    fi
    
    # Archive logs
    if [[ -d "$LOG_DIR" ]]; then
        log "Archiving logs to ${LOG_DIR}/archive_${TIMESTAMP}.tar.gz"
        tar -czf "${LOG_DIR}/archive_${TIMESTAMP}.tar.gz" -C "$LOG_DIR" . 2>/dev/null || true
    fi
    
    if [[ $exit_code -eq 0 ]]; then
        log_success "Canary deployment completed successfully"
    else
        log_error "Canary deployment failed with exit code $exit_code"
    fi
    
    exit $exit_code
}

# Set trap for cleanup
trap cleanup EXIT INT TERM

# Parse command line arguments
parse_args() {
    while [[ $# -gt 0 ]]; do
        case $1 in
            --config)
                CONFIG_FILE="$2"
                shift 2
                ;;
            --env|--environment)
                ENVIRONMENT="$2"
                shift 2
                ;;
            --dry-run)
                DRY_RUN=true
                shift
                ;;
            --skip-tests)
                SKIP_TESTS=true
                shift
                ;;
            --auto-promote)
                AUTO_PROMOTE=true
                shift
                ;;
            --max-runtime)
                MAX_RUNTIME_HOURS="$2"
                shift 2
                ;;
            -h|--help)
                show_help
                exit 0
                ;;
            *)
                log_error "Unknown option: $1"
                show_help
                exit 1
                ;;
        esac
    done
    
    # Validate required arguments
    if [[ -z "$CONFIG_FILE" ]]; then
        log_error "Config file is required (--config)"
        exit 1
    fi
    
    if [[ -z "$ENVIRONMENT" ]]; then
        log_error "Environment is required (--env)"
        exit 1
    fi
}

show_help() {
    cat << EOF
Enhanced Canary Deployment Script for V7/V8 Research Programs

Usage: $0 [OPTIONS]

Required Options:
    --config FILE       Canary configuration file (e.g., configs/canary_v7v8.yaml)
    --env ENV          Target environment (staging, production)

Optional Options:
    --dry-run          Run in dry-run mode (no actual traffic changes)
    --skip-tests       Skip pre-deployment tests
    --auto-promote     Automatically promote successful canaries
    --max-runtime N    Maximum runtime in hours (default: 8)
    -h, --help         Show this help message

Examples:
    $0 --config configs/canary_v7v8.yaml --env staging
    $0 --config configs/canary_v7v8.yaml --env production --auto-promote
    $0 --config configs/canary_v7v8.yaml --env staging --dry-run
EOF
}

# Validation functions
validate_environment() {
    log "Validating deployment environment..."
    
    # Check required files
    local required_files=(
        "$CONFIG_FILE"
        "${PROJECT_ROOT}/scripts/online_canary_v7v8.py"
        "${PROJECT_ROOT}/scripts/canary_dashboard.py"
        "${PROJECT_ROOT}/scripts/test_canary_guards.py"
    )
    
    for file in "${required_files[@]}"; do
        if [[ ! -f "$file" ]]; then
            log_error "Required file not found: $file"
            exit 1
        fi
    done
    
    # Check Python dependencies
    log "Checking Python dependencies..."
    python3 -c "import yaml, aiohttp, numpy, scipy" 2>/dev/null || {
        log_error "Missing Python dependencies. Install with: pip install pyyaml aiohttp numpy scipy"
        exit 1
    }
    
    # Validate configuration file
    log "Validating configuration file..."
    python3 -c "
import yaml
import sys
try:
    with open('$CONFIG_FILE') as f:
        config = yaml.safe_load(f)
    
    # Basic validation
    required_keys = ['variants', 'guards', 'monitoring']
    for key in required_keys:
        if key not in config:
            print(f'Missing required config key: {key}')
            sys.exit(1)
    
    print('Configuration validation passed')
except Exception as e:
    print(f'Configuration validation failed: {e}')
    sys.exit(1)
" || exit 1
    
    # Create log directory
    mkdir -p "$LOG_DIR"
    
    # Check environment-specific requirements
    case "$ENVIRONMENT" in
        staging)
            log "Validating staging environment..."
            # Add staging-specific checks
            ;;
        production)
            log "Validating production environment..."
            log_warning "Deploying to PRODUCTION environment"
            
            if [[ "$DRY_RUN" == "false" ]]; then
                read -p "Are you sure you want to deploy to production? (yes/no): " -r
                if [[ ! $REPLY =~ ^[Yy][Ee][Ss]$ ]]; then
                    log "Production deployment cancelled by user"
                    exit 0
                fi
            fi
            ;;
        *)
            log_error "Unknown environment: $ENVIRONMENT"
            exit 1
            ;;
    esac
    
    log_success "Environment validation passed"
}

# Pre-deployment tests
run_tests() {
    if [[ "$SKIP_TESTS" == "true" ]]; then
        log_warning "Skipping pre-deployment tests"
        return 0
    fi
    
    log "Running pre-deployment tests..."
    
    # Run canary guard tests
    log "Testing canary guards..."
    cd "$PROJECT_ROOT"
    python3 scripts/test_canary_guards.py > "${LOG_DIR}/test_results_${TIMESTAMP}.log" 2>&1 || {
        log_error "Canary guard tests failed. See ${LOG_DIR}/test_results_${TIMESTAMP}.log"
        exit 1
    }
    
    # Test configuration parsing
    log "Testing configuration parsing..."
    python3 -c "
import sys
sys.path.append('scripts')
from online_canary_v7v8 import CanaryController
try:
    controller = CanaryController('$CONFIG_FILE')
    print('Configuration parsing successful')
except Exception as e:
    print(f'Configuration parsing failed: {e}')
    sys.exit(1)
" || exit 1
    
    log_success "Pre-deployment tests passed"
}

# Service health checks
check_service_health() {
    local service_name=$1
    local health_url=$2
    local max_attempts=30
    local attempt=1
    
    log "Checking health of $service_name..."
    
    while [[ $attempt -le $max_attempts ]]; do
        if curl -sf "$health_url" >/dev/null 2>&1; then
            log_success "$service_name is healthy"
            return 0
        fi
        
        log "Attempt $attempt/$max_attempts: $service_name not ready, waiting..."
        sleep 10
        ((attempt++))
    done
    
    log_error "$service_name failed health check after $max_attempts attempts"
    return 1
}

# Deploy services
deploy_services() {
    log "Deploying canary services..."
    
    # Parse variants from config to determine which services to deploy
    local variants
    variants=$(python3 -c "
import yaml
with open('$CONFIG_FILE') as f:
    config = yaml.safe_load(f)
for variant in config['variants']:
    print(variant['name'])
")
    
    # Deploy each variant
    for variant in $variants; do
        log "Deploying variant: $variant"
        
        case "$variant" in
            *v6*)
                deploy_v6_service "$variant"
                ;;
            *v7*)
                deploy_v7_service "$variant"
                ;;
            *v8*)
                deploy_v8_service "$variant"
                ;;
            *)
                log_warning "Unknown variant type: $variant"
                ;;
        esac
    done
    
    # Wait for all services to be healthy
    log "Waiting for services to become healthy..."
    sleep 30
    
    # Check health endpoints from config
    python3 -c "
import yaml
with open('$CONFIG_FILE') as f:
    config = yaml.safe_load(f)
health_checks = config.get('monitoring', {}).get('health_checks', [])
for url in health_checks:
    print(url)
" | while read -r health_url; do
        if [[ -n "$health_url" ]]; then
            service_name=$(echo "$health_url" | sed 's|http://||' | cut -d: -f1)
            if [[ "$DRY_RUN" == "false" ]]; then
                check_service_health "$service_name" "$health_url"
            else
                log "DRY RUN: Would check health of $service_name at $health_url"
            fi
        fi
    done
    
    log_success "Service deployment completed"
}

deploy_v6_service() {
    local variant_name=$1
    log "Deploying V6 service for $variant_name"
    
    if [[ "$DRY_RUN" == "false" ]]; then
        # Add actual V6 deployment commands here
        # Example: docker-compose up -d v6-service
        log "V6 service deployment would happen here"
    else
        log "DRY RUN: Would deploy V6 service for $variant_name"
    fi
}

deploy_v7_service() {
    local variant_name=$1
    log "Deploying V7 service for $variant_name"
    
    if [[ "$DRY_RUN" == "false" ]]; then
        # Add actual V7 deployment commands here
        # Example: docker-compose up -d v7-service
        log "V7 service deployment would happen here"
    else
        log "DRY RUN: Would deploy V7 service for $variant_name"
    fi
}

deploy_v8_service() {
    local variant_name=$1
    log "Deploying V8 service for $variant_name"
    
    if [[ "$DRY_RUN" == "false" ]]; then
        # Add actual V8 deployment commands here
        # Example: docker-compose up -d v8-service
        log "V8 service deployment would happen here"
    else
        log "DRY RUN: Would deploy V8 service for $variant_name"
    fi
}

# Start canary controller
start_canary_controller() {
    log "Starting canary controller..."
    
    local canary_args=(
        "--config" "$CONFIG_FILE"
    )
    
    if [[ "$DRY_RUN" == "true" ]]; then
        canary_args+=("--dry-run")
    fi
    
    # Start controller in background
    cd "$PROJECT_ROOT"
    nohup python3 scripts/online_canary_v7v8.py "${canary_args[@]}" \
        > "${LOG_DIR}/canary_controller_${TIMESTAMP}.log" 2>&1 &
    CANARY_PID=$!
    
    log "Canary controller started (PID: $CANARY_PID)"
    
    # Wait a moment to ensure it started successfully
    sleep 5
    if ! kill -0 "$CANARY_PID" 2>/dev/null; then
        log_error "Canary controller failed to start"
        exit 1
    fi
    
    log_success "Canary controller running successfully"
}

# Start dashboard
start_dashboard() {
    log "Starting canary dashboard..."
    
    cd "$PROJECT_ROOT"
    nohup python3 scripts/canary_dashboard.py --log-dir "$LOG_DIR" \
        > "${LOG_DIR}/dashboard_${TIMESTAMP}.log" 2>&1 &
    DASHBOARD_PID=$!
    
    log "Dashboard started (PID: $DASHBOARD_PID)"
    log "Dashboard logs: ${LOG_DIR}/dashboard_${TIMESTAMP}.log"
    
    # Brief startup delay
    sleep 3
    
    if ! kill -0 "$DASHBOARD_PID" 2>/dev/null; then
        log_warning "Dashboard failed to start (non-critical)"
        DASHBOARD_PID=""
    else
        log_success "Dashboard running successfully"
    fi
}

# Monitor canary deployment
monitor_deployment() {
    log "Monitoring canary deployment..."
    log "Controller PID: ${CANARY_PID:-none}"
    log "Dashboard PID: ${DASHBOARD_PID:-none}"
    log "Max runtime: ${MAX_RUNTIME_HOURS} hours"
    
    local start_time
    start_time=$(date +%s)
    local max_runtime_seconds=$((MAX_RUNTIME_HOURS * 3600))
    
    while true; do
        # Check if canary controller is still running
        if [[ -n "${CANARY_PID:-}" ]] && ! kill -0 "$CANARY_PID" 2>/dev/null; then
            log "Canary controller has exited"
            break
        fi
        
        # Check runtime limit
        local current_time
        current_time=$(date +%s)
        local elapsed=$((current_time - start_time))
        
        if [[ $elapsed -gt $max_runtime_seconds ]]; then
            log_warning "Maximum runtime reached (${MAX_RUNTIME_HOURS}h), stopping canary"
            break
        fi
        
        # Check for completion or failure status
        if [[ -f "${LOG_DIR}/canary_controller_${TIMESTAMP}.log" ]]; then
            local status_line
            status_line=$(tail -n 20 "${LOG_DIR}/canary_controller_${TIMESTAMP}.log" | grep -E "(COMPLETED|FAILED|promoted|reverted)" | tail -n 1 || echo "")
            
            if [[ -n "$status_line" ]]; then
                if echo "$status_line" | grep -q -E "(promoted|COMPLETED)"; then
                    log_success "Canary deployment completed successfully"
                    break
                elif echo "$status_line" | grep -q -E "(reverted|FAILED)"; then
                    log_error "Canary deployment failed"
                    exit 1
                fi
            fi
        fi
        
        # Progress update
        local hours_elapsed=$((elapsed / 3600))
        local minutes_elapsed=$(((elapsed % 3600) / 60))
        log "Runtime: ${hours_elapsed}h ${minutes_elapsed}m"
        
        sleep 60  # Check every minute
    done
    
    log_success "Canary monitoring completed"
}

# Generate deployment report
generate_report() {
    log "Generating deployment report..."
    
    local report_file="${LOG_DIR}/deployment_report_${TIMESTAMP}.md"
    
    cat > "$report_file" << EOF
# Canary Deployment Report

**Timestamp**: $(date)
**Environment**: $ENVIRONMENT
**Config File**: $CONFIG_FILE
**Dry Run**: $DRY_RUN

## Deployment Summary

- **Status**: $(if [[ $? -eq 0 ]]; then echo "SUCCESS"; else echo "FAILED"; fi)
- **Duration**: $(date -d@$(($(date +%s) - $(date +%s))) -u +%H:%M:%S)
- **Controller PID**: ${CANARY_PID:-N/A}
- **Dashboard PID**: ${DASHBOARD_PID:-N/A}

## Logs

- **Controller Log**: canary_controller_${TIMESTAMP}.log
- **Dashboard Log**: dashboard_${TIMESTAMP}.log
- **Test Results**: test_results_${TIMESTAMP}.log

## Next Steps

EOF

    if [[ $? -eq 0 ]]; then
        cat >> "$report_file" << EOF
✅ Canary deployment completed successfully.

### Post-Deployment Actions
1. Monitor production metrics for 24 hours
2. Review guard violation logs
3. Update deployment runbook with lessons learned
4. Schedule follow-up analysis meeting
EOF
    else
        cat >> "$report_file" << EOF
❌ Canary deployment failed.

### Recovery Actions
1. Review error logs in detail
2. Execute rollback procedure if necessary
3. Document failure causes and lessons learned
4. Schedule post-mortem analysis
EOF
    fi
    
    log_success "Deployment report generated: $report_file"
}

# Main execution function
main() {
    log "Starting Enhanced Canary Deployment for V7/V8 Research Programs"
    log "================================================================"
    
    parse_args "$@"
    
    log "Configuration:"
    log "  Config File: $CONFIG_FILE"
    log "  Environment: $ENVIRONMENT"
    log "  Dry Run: $DRY_RUN"
    log "  Skip Tests: $SKIP_TESTS"
    log "  Auto Promote: $AUTO_PROMOTE"
    log "  Max Runtime: ${MAX_RUNTIME_HOURS}h"
    log ""
    
    # Execution pipeline
    validate_environment
    run_tests
    deploy_services
    start_canary_controller
    start_dashboard
    monitor_deployment
    generate_report
    
    log_success "Canary deployment pipeline completed successfully!"
}

# Execute main function with all arguments
main "$@"