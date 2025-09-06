# ARC Trace Replay System

A comprehensive web-based system for viewing and analyzing ARC (Abstraction and Reasoning Corpus) solver traces with interactive playback and comparison capabilities.

## 🚀 Quick Start

1. **Browse Traces**: Open `/replay/index.html` to see all available traces
2. **Play a Trace**: Click "Play" on any trace card to open the replay player
3. **Compare Traces**: Select multiple traces and click "Compare Traces" for side-by-side analysis
4. **Load Custom Traces**: Use "Load Custom Trace" to analyze your own trace files

## 📁 Files Structure

```
replay/
├── index.html          # Main hub page - browse all traces
├── compare.html        # Side-by-side comparison view
├── styles/
│   └── shared.css     # Shared styling system
└── README.md          # This file

web/
└── arc_replay.html    # Enhanced replay player with URL parameter support
```

## 🎯 Features

### Main Hub (`/replay/index.html`)
- **Trace Discovery**: Automatically loads traces from `traces/showcase/manifest.json`
- **Metadata Display**: Shows trace information including duration, grid size, build info
- **Tamper Detection**: Red "TAMPER" pill if file hash doesn't match manifest
- **Deep Links**: Support for `?file=filename` URL parameters
- **Compare Mode**: Select multiple traces for side-by-side analysis
- **Custom Trace Upload**: Load and analyze custom trace files

### Replay Player (`/web/arc_replay.html`)
- **Enhanced URL Support**: 
  - `?file=filename` - Load specific trace from showcase
  - `?custom=true` - Load custom trace from session storage
- **Tamper Detection**: Visual indicator if trace has been modified
- **Multiple Format Support**: Handles both timeline and frame-based trace formats
- **Interactive Controls**: Play/pause, step-through, speed control, timeline scrubbing
- **Multi-Panel Display**: Grid visualization, hypotheses, metrics, and safety gauge

### Compare View (`/replay/compare.html`)
- **Synchronized Playback**: Option to sync or independently control two traces
- **Visual Diff Indicators**: Highlights when frames differ between traces
- **Side-by-Side Analysis**: Compare grids, hypotheses, and metrics simultaneously
- **Timeline Synchronization**: Aligned timeline markers for temporal analysis

## 🔗 URL Parameters

### Main Hub
```
/replay/index.html?file=test_hyp_001_42_83b54493.json
```
- Redirects directly to replay player with specified file

### Replay Player
```
/web/arc_replay.html?file=test_hyp_001_42_83b54493.json
/web/arc_replay.html?custom=true
```
- `file`: Load specific trace from showcase directory
- `custom`: Load custom trace from session storage

### Compare View
```
/replay/compare.html?files=file1.json,file2.json
```
- `files`: Comma-separated list of trace files to compare

## 🛡️ Security Features

### Tamper Detection
The system validates trace integrity by comparing file hashes with the manifest:
- **Green Checkmark**: ✓ Trace is authentic and unmodified
- **Red Warning**: ⚠️ TAMPER - File has been modified since generation

### Safe File Handling
- Client-side only operation (no server uploads required)
- JSON validation before processing
- Graceful error handling for malformed files

## 🎨 Visual Design

### Color Scheme
- **Background**: Dark theme with blue/gray gradients
- **Primary**: Blue (#60a5fa) for main actions and selections
- **Secondary**: Green (#34d399) for success states and comparisons  
- **Warning**: Red (#ef4444) for tamper detection and errors
- **Accent**: Purple (#7c3aed) for interactive elements

### Typography
- **Monospace**: Monaco, Consolas, SF Mono for technical data
- **Consistent**: Shared styling system across all components

## 🔧 Technical Details

### Supported Trace Formats
1. **Timeline Format**: Events with timestamps and operations
2. **Frame Format**: Pre-processed frames with grid states
3. **Legacy Format**: Automatic conversion from various formats

### Performance Optimizations
- **Lazy Loading**: Traces loaded on-demand
- **Canvas Optimization**: Hardware-accelerated grid rendering
- **Memory Management**: Efficient frame data structures

### Browser Compatibility
- **Modern Browsers**: Chrome 90+, Firefox 88+, Safari 14+
- **Features Used**: ES6+, Canvas API, Fetch API, CSS Grid
- **No Dependencies**: Pure JavaScript/HTML/CSS implementation

## 📊 Trace Analysis Features

### Grid Visualization
- **ARC Color Palette**: Standard 10-color ARC grid representation
- **Pixel Perfect**: Sharp rendering for precise analysis
- **Responsive**: Automatic scaling to container size

### Hypothesis Tracking
- **Ranked Display**: Shows top-K hypotheses with confidence scores
- **Temporal Evolution**: Track how hypotheses change over time
- **Comparison Mode**: Side-by-side hypothesis analysis

### Metrics Dashboard
- **VOI Tracking**: Value of Information over time
- **CRM Efficiency**: Cognitive Resource Management metrics
- **Memory Usage**: Visual memory consumption indicators
- **Performance Counters**: Compute cycles and processing stats

### Safety Analysis
- **Safety Gauge**: Visual safety score representation
- **Risk Metrics**: Dominance margin, ECE score, confidence levels
- **Temporal Trends**: How safety metrics evolve during solving

## 🚀 Deployment

### Local Development
1. Serve files from project root (required for CORS)
2. Access via `http://localhost:port/replay/index.html`
3. Ensure `traces/showcase/` directory contains manifest and trace files

### Production Deployment
- Static hosting compatible (GitHub Pages, Netlify, etc.)
- No server-side processing required
- CDN friendly for global distribution

## 🔮 Future Enhancements

### Planned Features
- **Export Capabilities**: Save analysis results and screenshots
- **Advanced Filtering**: Filter traces by metadata, performance, etc.
- **Annotation System**: Add notes and bookmarks to traces
- **Batch Analysis**: Analyze multiple traces automatically
- **Performance Benchmarking**: Compare solver performance metrics

### Integration Possibilities
- **CI/CD Integration**: Automated trace analysis in build pipelines  
- **Research Tools**: Export data for academic analysis
- **Solver Development**: Real-time debugging and profiling support

## 📝 Contributing

### Adding New Features
1. Follow the existing code style and structure
2. Update this README with new functionality
3. Test across different browsers and trace formats
4. Consider backward compatibility with existing URLs

### Reporting Issues
Include:
- Browser version and OS
- Steps to reproduce
- Sample trace file (if applicable)
- Console errors or warnings

---

**Built for the ARC (Abstraction and Reasoning Corpus) project**  
**Version**: 1.0.0  
**Last Updated**: 2025-09-03