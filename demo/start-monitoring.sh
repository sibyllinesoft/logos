#!/bin/bash

# Mini-ARC Demo - Backstage Monitoring System Startup Script
# Starts the monitoring API and opens the backstage panel

set -e

# Configuration
MONITORING_PORT=${MONITORING_PORT:-8080}
WEB_PORT=${WEB_PORT:-8000}
BROWSER=${BROWSER:-}

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if a port is available
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 1  # Port is in use
    else
        return 0  # Port is available
    fi
}

# Function to cleanup background processes
cleanup() {
    print_status "Shutting down monitoring system..."
    
    if [[ ! -z "$MONITORING_PID" ]] && kill -0 $MONITORING_PID 2>/dev/null; then
        print_status "Stopping monitoring API (PID: $MONITORING_PID)..."
        kill $MONITORING_PID 2>/dev/null || true
        wait $MONITORING_PID 2>/dev/null || true
    fi
    
    if [[ ! -z "$WEB_SERVER_PID" ]] && kill -0 $WEB_SERVER_PID 2>/dev/null; then
        print_status "Stopping web server (PID: $WEB_SERVER_PID)..."
        kill $WEB_SERVER_PID 2>/dev/null || true
        wait $WEB_SERVER_PID 2>/dev/null || true
    fi
    
    print_success "Monitoring system stopped"
    exit 0
}

# Function to open URL in browser
open_browser() {
    local url=$1
    local browser_cmd=""
    
    if [[ ! -z "$BROWSER" ]]; then
        browser_cmd="$BROWSER"
    elif command -v xdg-open > /dev/null; then
        browser_cmd="xdg-open"
    elif command -v open > /dev/null; then
        browser_cmd="open"
    elif command -v start > /dev/null; then
        browser_cmd="start"
    else
        print_warning "Could not detect browser. Please open manually: $url"
        return 1
    fi
    
    print_status "Opening browser with: $browser_cmd $url"
    $browser_cmd "$url" 2>/dev/null &
}

# Function to show help
show_help() {
    echo "Mini-ARC Demo - Backstage Monitoring System"
    echo "Usage: $0 [options]"
    echo ""
    echo "Options:"
    echo "  -p, --port PORT      Monitoring API port (default: 8080)"
    echo "  -w, --web-port PORT  Web server port (default: 8000)"
    echo "  -b, --browser CMD    Browser command to open dashboard"
    echo "  -n, --no-browser     Don't open browser automatically"
    echo "  -h, --help           Show this help message"
    echo ""
    echo "Environment Variables:"
    echo "  MONITORING_PORT      Same as --port"
    echo "  WEB_PORT            Same as --web-port"
    echo "  BROWSER             Same as --browser"
    echo ""
    echo "Examples:"
    echo "  $0                              # Start with default settings"
    echo "  $0 -p 9090 -w 3000             # Custom ports"
    echo "  $0 -b firefox                  # Use specific browser"
    echo "  $0 -n                          # Don't open browser"
}

# Parse command line arguments
OPEN_BROWSER=true

while [[ $# -gt 0 ]]; do
    case $1 in
        -p|--port)
            MONITORING_PORT="$2"
            shift 2
            ;;
        -w|--web-port)
            WEB_PORT="$2"
            shift 2
            ;;
        -b|--browser)
            BROWSER="$2"
            shift 2
            ;;
        -n|--no-browser)
            OPEN_BROWSER=false
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Set up signal handlers for cleanup
trap cleanup SIGINT SIGTERM

# Banner
echo "╔═══════════════════════════════════════════════╗"
echo "║        Mini-ARC Demo Monitoring System        ║"
echo "║              Backstage Risk Panel             ║"
echo "╚═══════════════════════════════════════════════╝"
echo ""

# Check if Node.js is available
if ! command -v node > /dev/null; then
    print_error "Node.js is not installed or not in PATH"
    print_error "Please install Node.js to run the monitoring API"
    exit 1
fi

# Check if Python is available for web server
PYTHON_CMD=""
if command -v python3 > /dev/null; then
    PYTHON_CMD="python3"
elif command -v python > /dev/null; then
    PYTHON_CMD="python"
else
    print_error "Python is not installed or not in PATH"
    print_error "Please install Python to serve the web interface"
    exit 1
fi

# Verify required files exist
REQUIRED_FILES=(
    "monitoring-api.js"
    "metrics-collector.js"
    "backstage-panel.html"
    "backstage-panel.js"
    "backstage-panel.css"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$file" ]]; then
        print_error "Required file missing: $file"
        print_error "Please ensure all monitoring system files are present"
        exit 1
    fi
done

# Check if ports are available
if ! check_port $MONITORING_PORT; then
    print_error "Port $MONITORING_PORT is already in use"
    print_error "Please choose a different port with -p option or stop the service using that port"
    exit 1
fi

if ! check_port $WEB_PORT; then
    print_error "Port $WEB_PORT is already in use"
    print_error "Please choose a different port with -w option or stop the service using that port"
    exit 1
fi

print_success "Pre-flight checks passed"
echo ""

# Start monitoring API
print_status "Starting monitoring API on port $MONITORING_PORT..."
MONITORING_PORT=$MONITORING_PORT node monitoring-api.js &
MONITORING_PID=$!

# Give the API a moment to start
sleep 2

# Check if monitoring API started successfully
if ! kill -0 $MONITORING_PID 2>/dev/null; then
    print_error "Failed to start monitoring API"
    exit 1
fi

print_success "Monitoring API started (PID: $MONITORING_PID)"

# Start web server for dashboard
print_status "Starting web server on port $WEB_PORT..."
$PYTHON_CMD -m http.server $WEB_PORT > /dev/null 2>&1 &
WEB_SERVER_PID=$!

# Give the web server a moment to start
sleep 1

# Check if web server started successfully
if ! kill -0 $WEB_SERVER_PID 2>/dev/null; then
    print_error "Failed to start web server"
    cleanup
    exit 1
fi

print_success "Web server started (PID: $WEB_SERVER_PID)"

# Display connection information
echo ""
echo "┌─────────────────────────────────────────────┐"
echo "│               System Ready                  │"
echo "├─────────────────────────────────────────────┤"
echo "│ Monitoring API:  http://localhost:$MONITORING_PORT      │"
echo "│ Backstage Panel: http://localhost:$WEB_PORT           │"
echo "│                                             │"
echo "│ Direct URLs:                                │"
echo "│ • Dashboard: /backstage-panel.html          │"
echo "│ • API Health: /api/health                   │"
echo "│ • All Metrics: /api/metrics                 │"
echo "└─────────────────────────────────────────────┘"
echo ""

# Open browser if requested
if [[ "$OPEN_BROWSER" == "true" ]]; then
    DASHBOARD_URL="http://localhost:$WEB_PORT/backstage-panel.html"
    print_status "Opening dashboard in browser..."
    
    # Give services a moment to fully initialize
    sleep 1
    
    if open_browser "$DASHBOARD_URL"; then
        print_success "Dashboard opened in browser"
    else
        print_warning "Please open manually: $DASHBOARD_URL"
    fi
else
    print_status "Browser opening disabled. Manual URL: http://localhost:$WEB_PORT/backstage-panel.html"
fi

echo ""
print_status "Monitoring system is running..."
print_status "Press Ctrl+C to stop all services"
echo ""

# Display real-time status
print_status "System Status:"
echo "  • Monitoring API: Running on port $MONITORING_PORT"
echo "  • Web Server: Running on port $WEB_PORT"
echo "  • Dashboard: http://localhost:$WEB_PORT/backstage-panel.html"
echo ""

print_status "Available API Endpoints:"
echo "  • GET /api/health      - System health check"
echo "  • GET /api/metrics     - All metrics data"
echo "  • GET /api/dominance   - Dominance counter"
echo "  • GET /api/performance - Performance metrics"
echo "  • GET /api/memory      - Memory statistics"
echo "  • GET /api/system      - System information"
echo "  • GET /api/alerts      - Current alerts"
echo "  • GET /api/export      - Export all data"
echo ""

print_success "🎪 Ready for your Mini-ARC demo!"
echo ""

# Keep the script running and monitor processes
while true; do
    sleep 5
    
    # Check if monitoring API is still running
    if ! kill -0 $MONITORING_PID 2>/dev/null; then
        print_error "Monitoring API has stopped unexpectedly"
        cleanup
        exit 1
    fi
    
    # Check if web server is still running
    if ! kill -0 $WEB_SERVER_PID 2>/dev/null; then
        print_error "Web server has stopped unexpectedly"
        cleanup
        exit 1
    fi
done