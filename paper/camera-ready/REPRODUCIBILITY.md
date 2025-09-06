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

Built on: Wed Sep  3 14:33:56 EDT 2025
System: Linux exnihilo 6.14.0-29-generic #29-Ubuntu SMP PREEMPT_DYNAMIC Thu Aug  7 18:32:38 UTC 2025 x86_64 x86_64 x86_64 GNU/Linux
LaTeX: pdfTeX 3.141592653-2.6-1.40.26 (TeX Live 2025/dev/Debian)
