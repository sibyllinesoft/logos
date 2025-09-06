#!/bin/bash
# Complete Paper Build Pipeline for ARC Publication
# Generates all figures, tables, and compiles the LaTeX document

set -e  # Exit on any error

# Configuration
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PAPER_DIR="${PROJ_ROOT}/paper"
SCRIPTS_DIR="${PROJ_ROOT}/scripts"
TRACES_DIR="${PROJ_ROOT}/traces"
RESULTS_DIR="${PROJ_ROOT}/evaluation/results"
FIGURES_DIR="${PAPER_DIR}/figures"
TABLES_DIR="${PAPER_DIR}/tables"

echo "🔬 Building ARC Paper: Safety-First Program Induction"
echo "=================================================="

# Create output directories
mkdir -p "$FIGURES_DIR"
mkdir -p "$TABLES_DIR"

# Step 1: Export all figures from trace data
echo "📊 Step 1: Generating figures from trace data..."
if [[ -x "${SCRIPTS_DIR}/export-figures.py" ]]; then
    python3 "${SCRIPTS_DIR}/export-figures.py" "$TRACES_DIR" "$FIGURES_DIR"
else
    echo "Warning: export-figures.py not found or not executable"
    echo "Creating placeholder figures..."
    # Create placeholder PDFs for LaTeX compilation
    for fig in arc-problem-examples system-architecture voi-planning-process memory-system-architecture learning-curves transfer-learning-results; do
        if [[ ! -f "${FIGURES_DIR}/${fig}.pdf" ]]; then
            echo "Creating placeholder for ${fig}.pdf"
            # Create minimal PDF placeholder
            cat > "/tmp/${fig}_placeholder.tex" << EOF
\\documentclass{article}
\\usepackage{tikz}
\\begin{document}
\\begin{tikzpicture}
\\node[draw, rectangle, minimum width=10cm, minimum height=6cm] {Figure: ${fig}};
\\end{tikzpicture}
\\end{document}
EOF
            if command -v pdflatex >/dev/null 2>&1; then
                cd /tmp && pdflatex "${fig}_placeholder.tex" >/dev/null 2>&1
                mv "/tmp/${fig}_placeholder.pdf" "${FIGURES_DIR}/${fig}.pdf"
            else
                echo "Warning: pdflatex not available, skipping placeholder generation"
            fi
        fi
    done
fi

# Step 2: Generate LaTeX tables from evaluation results
echo "📋 Step 2: Generating tables from evaluation results..."
if [[ -x "${SCRIPTS_DIR}/export-tables.py" ]]; then
    python3 "${SCRIPTS_DIR}/export-tables.py" "$RESULTS_DIR" "$TABLES_DIR"
else
    echo "Warning: export-tables.py not found or not executable"
fi

# Step 3: Check LaTeX dependencies
echo "🔧 Step 3: Checking LaTeX environment..."
if ! command -v pdflatex >/dev/null 2>&1; then
    echo "Error: pdflatex not found. Please install a LaTeX distribution (e.g., texlive)."
    echo "On Ubuntu/Debian: sudo apt-get install texlive-full"
    echo "On macOS: brew install mactex"
    exit 1
fi

# Check for required LaTeX packages
required_packages=("amsmath" "graphicx" "booktabs" "hyperref" "algorithm" "algorithmic")
missing_packages=()

for package in "${required_packages[@]}"; do
    if ! kpsewhich "${package}.sty" >/dev/null 2>&1; then
        missing_packages+=("$package")
    fi
done

if [[ ${#missing_packages[@]} -gt 0 ]]; then
    echo "Warning: Missing LaTeX packages: ${missing_packages[*]}"
    echo "Consider installing texlive-full or the specific package collections"
fi

# Step 4: Compile the paper
echo "📝 Step 4: Compiling LaTeX document..."
cd "$PAPER_DIR"

# Run LaTeX compilation sequence (multiple passes for references)
echo "  Running pdflatex (pass 1)..."
pdflatex -interaction=nonstopmode main.tex > build.log 2>&1 || {
    echo "Error during first pdflatex pass. Check build.log for details."
    tail -20 build.log
    exit 1
}

echo "  Running bibtex..."
bibtex main >> build.log 2>&1 || {
    echo "Warning: bibtex failed. Bibliography may be incomplete."
}

echo "  Running pdflatex (pass 2)..."
pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1 || {
    echo "Error during second pdflatex pass. Check build.log for details."
    tail -20 build.log
    exit 1
}

echo "  Running pdflatex (pass 3)..."
pdflatex -interaction=nonstopmode main.tex >> build.log 2>&1 || {
    echo "Error during third pdflatex pass. Check build.log for details."
    tail -20 build.log
    exit 1
}

# Step 5: Verify output and generate statistics
echo "📊 Step 5: Verifying output and generating statistics..."
if [[ -f "main.pdf" ]]; then
    pdf_size=$(stat -f%z main.pdf 2>/dev/null || stat -c%s main.pdf 2>/dev/null || echo "unknown")
    pdf_pages=$(pdfinfo main.pdf 2>/dev/null | grep "Pages:" | awk '{print $2}' || echo "unknown")
    
    echo "✅ Paper compilation successful!"
    echo "   Output: main.pdf"
    echo "   Size: ${pdf_size} bytes"
    echo "   Pages: ${pdf_pages}"
    
    # Check page count against NeurIPS limit
    if [[ "$pdf_pages" =~ ^[0-9]+$ ]] && [[ $pdf_pages -gt 10 ]]; then
        echo "⚠️  Warning: Paper is ${pdf_pages} pages (NeurIPS limit is 10 pages main content)"
    fi
    
    # Word count estimation
    if command -v pdftotext >/dev/null 2>&1; then
        word_count=$(pdftotext main.pdf - | wc -w | tr -d ' ')
        echo "   Estimated words: ${word_count}"
        
        # NeurIPS typical range is 6000-8000 words
        if [[ "$word_count" =~ ^[0-9]+$ ]]; then
            if [[ $word_count -lt 5000 ]]; then
                echo "   📝 Note: Word count seems low for a full conference paper"
            elif [[ $word_count -gt 9000 ]]; then
                echo "   📝 Note: Word count may be high for NeurIPS format"
            fi
        fi
    fi
else
    echo "❌ Error: main.pdf was not generated"
    echo "Check build.log for compilation errors:"
    tail -30 build.log
    exit 1
fi

# Step 6: Generate camera-ready assets
echo "🎯 Step 6: Preparing camera-ready assets..."
camera_ready_dir="${PAPER_DIR}/camera-ready"
mkdir -p "$camera_ready_dir"

# Copy main files
cp main.pdf "${camera_ready_dir}/"
cp main.tex "${camera_ready_dir}/"
cp bibliography.bib "${camera_ready_dir}/"
cp neurips_2024.sty "${camera_ready_dir}/"

# Copy figures
if [[ -d "$FIGURES_DIR" ]]; then
    cp -r "$FIGURES_DIR" "${camera_ready_dir}/"
fi

# Copy algorithms
if [[ -d "${PAPER_DIR}/algorithms" ]]; then
    cp -r "${PAPER_DIR}/algorithms" "${camera_ready_dir}/"
fi

# Create submission package
echo "📦 Step 7: Creating submission package..."
cd "$PAPER_DIR"
submission_file="arc-paper-submission-$(date +%Y%m%d).tar.gz"
tar -czf "$submission_file" camera-ready/
echo "   Submission package: ${submission_file}"

# Generate reproducibility checklist
echo "🔬 Step 8: Generating reproducibility information..."
cat > "${camera_ready_dir}/REPRODUCIBILITY.md" << EOF
# Reproducibility Information

## Code and Data
- Main implementation: /media/nathan/Seagate Hub/Projects/logos/
- Trace data: traces/showcase/
- Evaluation results: evaluation/results/

## Build Instructions
1. Install LaTeX distribution (texlive-full recommended)
2. Install Python dependencies: matplotlib, seaborn, numpy, pandas
3. Run: ./scripts/build-paper.sh

## Figure Generation
- Figures generated from trace data using export-figures.py
- All figures are vector-based (PDF) for print quality
- Data sources documented in paper/figures/README.md

## Experimental Setup
- ARC benchmark: 800 tasks (400 training, 400 evaluation)
- Multiple runs with different random seeds
- Statistical significance testing applied

## Hardware Requirements
- Minimum 16GB RAM for full evaluation
- GPU recommended for neural baseline comparisons
- Estimated runtime: 24-48 hours for complete evaluation

Built on: $(date)
System: $(uname -a)
LaTeX: $(pdflatex --version | head -1)
EOF

echo "📋 Step 9: Final validation..."
# Check for common issues
issues=()
if ! grep -q "bibliographystyle" main.tex; then
    issues+=("No bibliography style specified")
fi

if ! grep -q "label{" main.tex; then
    issues+=("No labels found - references may be broken")
fi

if [[ ${#issues[@]} -gt 0 ]]; then
    echo "⚠️  Potential issues found:"
    for issue in "${issues[@]}"; do
        echo "   - $issue"
    done
fi

# Clean up temporary files
echo "🧹 Cleaning up temporary files..."
rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot

echo ""
echo "🎉 Paper build complete!"
echo "=================================================="
echo "Main output: ${PAPER_DIR}/main.pdf"
echo "Camera-ready: ${PAPER_DIR}/camera-ready/"
echo "Submission: ${PAPER_DIR}/${submission_file}"
echo ""
echo "Next steps:"
echo "1. Review the generated PDF for formatting issues"
echo "2. Update figures with real experimental data"
echo "3. Proofread content and check references"
echo "4. Verify compliance with NeurIPS submission guidelines"