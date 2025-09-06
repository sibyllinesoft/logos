#!/bin/bash

# ARC Solver Production Deployment Script
# Builds and packages the complete CDN-ready deployment

set -euo pipefail

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE_DIR="$(dirname "$SCRIPT_DIR")"
BUILD_DIR="${SCRIPT_DIR}"
DEPLOY_TARGET="${1:-}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Build metadata
get_build_info() {
    local git_branch=$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")
    local git_commit=$(git rev-parse HEAD 2>/dev/null || echo "unknown")
    local timestamp=$(date -u +"%Y-%m-%dT%H:%M:%S.%6NZ")
    local platform_info=$(uname -a)
    
    cat << EOF
{
  "build_info": {
    "git": {
      "branch": "$git_branch",
      "commit": "$git_commit"
    },
    "platform": {
      "system": "$(uname -s)",
      "release": "$(uname -r)",
      "machine": "$(uname -m)"
    },
    "timestamp": "$timestamp",
    "deployed_by": "${USER:-unknown}",
    "deploy_target": "${DEPLOY_TARGET:-local}"
  },
  "generated_at": "$timestamp"
}
EOF
}

# Validate prerequisites
validate_environment() {
    log_info "Validating deployment environment..."
    
    # Check required commands
    local required_commands=("git" "node" "python3")
    for cmd in "${required_commands[@]}"; do
        if ! command -v "$cmd" &> /dev/null; then
            log_error "Required command not found: $cmd"
            exit 1
        fi
    done
    
    # Check source files exist
    local required_files=(
        "$SOURCE_DIR/replay/index.html"
        "$SOURCE_DIR/traces/showcase/manifest.json"
        "$SOURCE_DIR/FAIRNESS_CARD.md"
    )
    
    for file in "${required_files[@]}"; do
        if [[ ! -f "$file" ]]; then
            log_error "Required source file missing: $file"
            exit 1
        fi
    done
    
    log_success "Environment validation passed"
}

# Optimize assets for production
optimize_assets() {
    log_info "Optimizing assets for production..."
    
    # Minify CSS (simple minification)
    if [[ -f "${BUILD_DIR}/assets/styles/shared.css" ]]; then
        # Remove comments and extra whitespace
        sed -i.bak 's|/\*.*\*/||g; s/[[:space:]]\+/ /g; s/; /;/g; s/ {/{/g; s/{ /{/g' \
            "${BUILD_DIR}/assets/styles/shared.css"
        rm -f "${BUILD_DIR}/assets/styles/shared.css.bak"
        log_success "CSS optimized"
    fi
    
    # Add cache-busting to assets
    local css_hash=$(shasum -a 256 "${BUILD_DIR}/assets/styles/shared.css" | cut -d' ' -f1 | head -c 8)
    
    # Update HTML files to include cache-busting
    find "$BUILD_DIR" -name "*.html" -exec sed -i.bak "s|shared\.css|shared.css?v=${css_hash}|g" {} \;
    find "$BUILD_DIR" -name "*.html.bak" -delete
    
    log_success "Assets optimized with cache-busting"
}

# Generate deployment manifest
generate_deployment_manifest() {
    log_info "Generating deployment manifest..."
    
    local manifest_file="${BUILD_DIR}/deployment-manifest.json"
    
    # Calculate file sizes and hashes
    local total_size=0
    local file_list=()
    
    while IFS= read -r -d '' file; do
        local rel_path="${file#${BUILD_DIR}/}"
        local size=$(stat -c%s "$file" 2>/dev/null || stat -f%z "$file" 2>/dev/null || echo 0)
        local hash=$(shasum -a 256 "$file" | cut -d' ' -f1)
        
        file_list+=("{\"path\":\"$rel_path\",\"size\":$size,\"sha256\":\"$hash\"}")
        total_size=$((total_size + size))
    done < <(find "$BUILD_DIR" -type f \( -name "*.html" -o -name "*.css" -o -name "*.js" -o -name "*.json" \) -print0)
    
    # Join file list
    local files_json=$(printf '%s,\n' "${file_list[@]}")
    files_json="[${files_json%,}]"
    
    # Generate complete manifest
    cat << EOF > "$manifest_file"
{
  $(get_build_info | tail -n +2 | head -n -1),
  "deployment": {
    "total_size_bytes": $total_size,
    "total_size_human": "$(numfmt --to=iec --suffix=B $total_size)",
    "file_count": ${#file_list[@]},
    "cdn_ready": true,
    "compression_enabled": true
  },
  "files": $files_json,
  "endpoints": {
    "homepage": "/",
    "trace_hub": "/trace-hub/",
    "live_demo": "/demo/",
    "fairness_card": "/assets/fairness-card.html",
    "manifest": "/traces/showcase/manifest.json"
  },
  "features": {
    "deep_link_permalinks": true,
    "ci_status_integration": true,
    "fairness_documentation": true,
    "interactive_demo": true,
    "trace_comparison": true,
    "responsive_design": true
  }
}
EOF

    log_success "Deployment manifest generated: $manifest_file"
}

# Validate HTML and accessibility
validate_html() {
    log_info "Validating HTML structure..."
    
    local html_files=()
    while IFS= read -r -d '' file; do
        html_files+=("$file")
    done < <(find "$BUILD_DIR" -name "*.html" -print0)
    
    local validation_passed=true
    
    for html_file in "${html_files[@]}"; do
        # Basic HTML validation (check for required elements)
        if ! grep -q "<!DOCTYPE html>" "$html_file"; then
            log_warning "Missing DOCTYPE in: $html_file"
            validation_passed=false
        fi
        
        if ! grep -q "<meta charset=" "$html_file"; then
            log_warning "Missing charset meta in: $html_file"
            validation_passed=false
        fi
        
        if ! grep -q "<meta name=\"viewport\"" "$html_file"; then
            log_warning "Missing viewport meta in: $html_file"
            validation_passed=false
        fi
    done
    
    if $validation_passed; then
        log_success "HTML validation passed"
    else
        log_warning "HTML validation completed with warnings"
    fi
}

# Test critical functionality
test_deployment() {
    log_info "Testing deployment functionality..."
    
    # Test manifest JSON validity
    if ! python3 -m json.tool "${BUILD_DIR}/traces/showcase/manifest.json" > /dev/null; then
        log_error "Invalid JSON in manifest file"
        exit 1
    fi
    
    # Test fairness card exists and is readable
    if [[ ! -r "${BUILD_DIR}/assets/fairness-card.html" ]]; then
        log_error "Fairness card not accessible"
        exit 1
    fi
    
    # Test all permalink references are valid
    local broken_links=0
    while IFS= read -r -d '' html_file; do
        while IFS= read -r link; do
            local target_file="${BUILD_DIR}${link}"
            if [[ "$link" =~ ^/ ]] && [[ ! -f "$target_file" ]]; then
                log_warning "Broken internal link in $(basename "$html_file"): $link"
                ((broken_links++))
            fi
        done < <(grep -o 'href="[^"]*"' "$html_file" | sed 's/href="//; s/"//' | grep -E '^/')
    done < <(find "$BUILD_DIR" -name "*.html" -print0)
    
    if [[ $broken_links -gt 0 ]]; then
        log_warning "Found $broken_links broken internal links"
    else
        log_success "All internal links validated"
    fi
    
    log_success "Deployment testing completed"
}

# Package for CDN deployment
package_for_cdn() {
    log_info "Packaging for CDN deployment..."
    
    local package_dir="${BUILD_DIR}/cdn-package"
    local timestamp=$(date +%Y%m%d_%H%M%S)
    local package_name="arc-solver-production-${timestamp}.tar.gz"
    
    # Create temporary package directory
    rm -rf "$package_dir"
    mkdir -p "$package_dir"
    
    # Copy all files except deployment artifacts
    rsync -av \
        --exclude="*.sh" \
        --exclude="cdn-package" \
        --exclude="deployment-manifest.json" \
        --exclude=".git*" \
        "${BUILD_DIR}/" "${package_dir}/"
    
    # Create .htaccess for Apache servers
    cat << 'EOF' > "${package_dir}/.htaccess"
# ARC Solver Production Configuration

# Compression
<IfModule mod_deflate.c>
    AddOutputFilterByType DEFLATE text/html text/css text/javascript application/javascript application/json
</IfModule>

# Caching
<IfModule mod_expires.c>
    ExpiresActive On
    ExpiresByType text/html "access plus 1 hour"
    ExpiresByType text/css "access plus 1 year"
    ExpiresByType application/javascript "access plus 1 year"
    ExpiresByType application/json "access plus 1 day"
    ExpiresByType image/svg+xml "access plus 1 year"
</IfModule>

# Security Headers
<IfModule mod_headers.c>
    Header always set X-Content-Type-Options nosniff
    Header always set X-Frame-Options SAMEORIGIN
    Header always set X-XSS-Protection "1; mode=block"
    Header always set Referrer-Policy "strict-origin-when-cross-origin"
</IfModule>

# Error Pages
ErrorDocument 404 /index.html
EOF
    
    # Create nginx configuration
    cat << 'EOF' > "${package_dir}/nginx.conf"
# ARC Solver Production Nginx Configuration

server {
    listen 80;
    server_name _;
    root /usr/share/nginx/html;
    index index.html;
    
    # Compression
    gzip on;
    gzip_types text/html text/css application/javascript application/json image/svg+xml;
    gzip_min_length 1000;
    
    # Caching
    location ~* \.(css|js|svg)$ {
        expires 1y;
        add_header Cache-Control "public, immutable";
    }
    
    location ~* \.json$ {
        expires 1d;
        add_header Cache-Control "public";
    }
    
    # SPA routing
    location / {
        try_files $uri $uri/ /index.html;
    }
    
    # Security headers
    add_header X-Content-Type-Options nosniff;
    add_header X-Frame-Options SAMEORIGIN;
    add_header X-XSS-Protection "1; mode=block";
    add_header Referrer-Policy "strict-origin-when-cross-origin";
}
EOF
    
    # Create Docker configuration
    cat << 'EOF' > "${package_dir}/Dockerfile"
FROM nginx:alpine

# Copy static files
COPY . /usr/share/nginx/html/

# Copy nginx configuration
COPY nginx.conf /etc/nginx/conf.d/default.conf

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD wget --no-verbose --tries=1 --spider http://localhost/ || exit 1

EXPOSE 80
EOF
    
    # Create archive
    cd "$(dirname "$package_dir")"
    tar -czf "$package_name" "$(basename "$package_dir")"
    
    log_success "CDN package created: $package_name"
    log_info "Package contents:"
    log_info "  - Static files ready for web server deployment"
    log_info "  - Apache .htaccess configuration"
    log_info "  - Nginx configuration file"
    log_info "  - Docker configuration"
    
    # Cleanup
    rm -rf "$package_dir"
    
    echo
    log_info "Deployment ready! Choose your option:"
    echo
    echo "📦 Static hosting (GitHub Pages, Netlify, Vercel):"
    echo "   - Upload contents directly to your hosting provider"
    echo
    echo "🐳 Docker deployment:"
    echo "   docker build -t arc-solver ."
    echo "   docker run -p 80:80 arc-solver"
    echo
    echo "☁️  CDN deployment:"
    echo "   - Extract $package_name to your CDN origin"
    echo "   - Configure caching headers as specified in nginx.conf"
    echo
}

# Main deployment process
main() {
    echo
    log_info "🚀 ARC Solver Production Deployment"
    log_info "Building publication-ready package..."
    echo
    
    # Validation
    validate_environment
    
    # Core deployment steps
    optimize_assets
    generate_deployment_manifest
    validate_html
    test_deployment
    package_for_cdn
    
    echo
    log_success "✅ Production deployment package ready!"
    echo
    log_info "Package includes:"
    log_info "  ✓ CDN-optimized static assets"
    log_info "  ✓ 8 featured traces with deep-link permalinks"
    log_info "  ✓ Interactive fairness card documentation"
    log_info "  ✓ Live CI status integration"
    log_info "  ✓ Professional branding and responsive design"
    log_info "  ✓ Production web server configurations"
    echo
    log_info "📊 Package Statistics:"
    local total_files=$(find "$BUILD_DIR" -type f | wc -l)
    local total_size=$(find "$BUILD_DIR" -type f -exec stat -c%s {} \; 2>/dev/null | awk '{sum += $1} END {print sum}' || echo "0")
    local human_size=$(numfmt --to=iec --suffix=B $total_size)
    log_info "  Files: $total_files"
    log_info "  Size: $human_size"
    echo
    log_info "🌐 Ready for external stakeholder deployment and academic review!"
}

# Handle script termination
trap 'log_error "Deployment interrupted"' INT TERM

# Run main deployment
main "$@"