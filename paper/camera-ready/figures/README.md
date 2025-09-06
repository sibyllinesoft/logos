# Figure Specifications and Export Checklist

This document defines the exact specifications for all figures in the ARC paper and provides a checklist for camera-ready export.

## Figure Requirements

### Publication Standards
- **Format**: Vector PDF (300+ DPI)
- **Fonts**: Times/serif family, minimum 10pt
- **Colors**: Print-safe, colorblind-friendly palette
- **Size**: Fit within column/page width constraints
- **Quality**: Camera-ready for print publication

### NeurIPS Formatting
- Single column: 5.5" width maximum
- Double column: 2.7" width maximum  
- Height: No more than 9" including caption
- Font consistency with main text

## Figure Specifications

### Figure 1: ARC Problem Examples
- **File**: `arc-problem-examples.pdf`
- **Layout**: 2×4 grid showing input/output pairs
- **Data Source**: Representative ARC tasks from evaluation set
- **Requirements**:
  - Show diversity of reasoning patterns
  - Clear grid lines and color coding
  - Proper ARC color palette (10 colors)
  - Subfigure labels (a), (b), (c), (d)
- **Caption**: "Representative ARC problems showcasing the diversity of reasoning patterns..."
- **Status**: ✅ Template ready, needs real ARC data

### Figure 2: System Architecture  
- **File**: `system-architecture.pdf`
- **Layout**: Block diagram with information flow
- **Data Source**: System design specification
- **Requirements**:
  - Clear component boundaries
  - Labeled information flows
  - Consistent color coding by component type
  - Professional diagram style
- **Caption**: "Architecture of our safety-first program induction system..."
- **Status**: ✅ Template ready

### Figure 3: VOI Planning Process
- **File**: `voi-planning-process.pdf` 
- **Layout**: 2-panel figure (entropy over time + action selection)
- **Data Source**: Planning traces from `traces/showcase/voi_*`
- **Requirements**:
  - Left panel: belief entropy reduction over planning steps
  - Right panel: VOI scores for different actions
  - Clear axis labels and legends
- **Caption**: "VOI planning process for program synthesis..."
- **Status**: ✅ Template ready, needs trace data integration

### Figure 4: Memory System Architecture
- **File**: `memory-system-architecture.pdf`
- **Layout**: Hierarchical memory components
- **Data Source**: Memory system design
- **Requirements**:
  - Clear hierarchy: working → episodic → semantic → long-term
  - Information flow arrows
  - Component interaction visualization
- **Caption**: "Cognitive memory system architecture showing interaction..."
- **Status**: ✅ Template ready

### Figure 5: Learning Curves
- **File**: `learning-curves.pdf`
- **Layout**: Single plot with multiple method curves
- **Data Source**: Training logs from `evaluation/results/training_curves.json`
- **Requirements**:
  - Our method prominently highlighted
  - Confidence intervals/error bars
  - Human baseline reference line
  - Final performance annotations
- **Caption**: "Learning curves showing solve rate improvement over training..."
- **Status**: ✅ Template ready, needs real training data

### Figure 6: Transfer Learning Results
- **File**: `transfer-learning-results.pdf`
- **Layout**: 2-panel (transfer matrix + benefit curves)
- **Data Source**: Transfer analysis from `evaluation/results/transfer_analysis.json`
- **Requirements**:
  - Left: heatmap of cross-family transfer effectiveness
  - Right: learning curves with/without transfer
  - Quantitative annotations
- **Caption**: "Transfer learning effectiveness across ARC task families..."
- **Status**: ✅ Template ready, needs transfer analysis data

## Data Integration Checklist

### Trace Data Integration
- [ ] VOI planning traces → Figure 3
- [ ] Memory system usage → Figure 4 annotations
- [ ] Solution trace examples → Figure 1 selection

### Evaluation Results Integration  
- [ ] Training curves → Figure 5
- [ ] Transfer analysis → Figure 6
- [ ] Performance metrics → Figure annotations

### Quality Assurance
- [ ] All figures compile without errors
- [ ] Font consistency across all figures
- [ ] Color accessibility (deuteranopia/protanopia safe)
- [ ] Print quality at 300 DPI
- [ ] File size reasonable (<1MB per figure)

## Export Pipeline

### Automated Generation
```bash
# Generate all figures from trace data
./scripts/export-figures.py traces/ paper/figures/

# Verify figure quality
./scripts/check-figure-quality.py paper/figures/
```

### Manual Review Points
1. **Figure 1**: Verify ARC problems are representative and diverse
2. **Figure 3**: Ensure VOI planning traces show clear information gain
3. **Figure 5**: Confirm learning curves show statistically significant improvement
4. **Figure 6**: Validate transfer learning claims with quantitative evidence

### Camera-Ready Checklist
- [ ] All figures use vector format (PDF)
- [ ] Font sizes readable in final layout
- [ ] Colors distinguish clearly in grayscale
- [ ] Captions are complete and informative
- [ ] Figure references in text match labels
- [ ] No placeholder or "TODO" content
- [ ] Files compressed optimally for submission

## Integration with Build System

The figure export is integrated with the paper build pipeline:

```bash
# Full paper build including figures
./scripts/build-paper.sh

# Figures only
./scripts/export-figures.py traces/showcase/ paper/figures/
```

### Data Sources Map
- `traces/showcase/voi_planning_*.json` → Figure 3
- `traces/showcase/memory_*.json` → Figure 4 data
- `evaluation/results/training_curves.json` → Figure 5  
- `evaluation/results/transfer_analysis.json` → Figure 6
- `evaluation/arc_problems/selected_examples.json` → Figure 1

### Quality Metrics
- Resolution: 300 DPI minimum
- File size: <500KB per figure (target)
- Load time: <2s per figure 
- Accessibility: WCAG AA contrast ratios
- Reproducibility: Fully generated from data, no manual editing

## Troubleshooting

### Common Issues
1. **Missing trace files**: Use mock data generation in export script
2. **LaTeX compilation errors**: Check figure path references
3. **Font inconsistencies**: Verify matplotlib rcParams setup
4. **Color issues**: Test with colorblind simulation tools

### Validation Commands
```bash
# Check all figures exist and are valid PDFs
find paper/figures/ -name "*.pdf" -exec pdfinfo {} \;

# Verify figure references in LaTeX
grep -n "includegraphics" paper/main.tex
grep -n "\\ref{fig:" paper/main.tex
```