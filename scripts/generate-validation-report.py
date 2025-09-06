#!/usr/bin/env python3
"""
Generate HTML Validation Report

Creates a comprehensive HTML report from trace validation results.
Includes summaries, detailed results, and visual comparisons.

Usage:
    python scripts/generate-validation-report.py --results-dir validation-output --output report.html
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import base64

class ValidationReportGenerator:
    """Generate comprehensive HTML validation reports."""
    
    def __init__(self, results_dir: Path):
        self.results_dir = results_dir
        self.reports_dir = results_dir / "reports"
        self.frames_dir = results_dir / "frames"
        
    def load_validation_results(self) -> Dict[str, Any]:
        """Load validation results from summary.json."""
        summary_file = self.reports_dir / "summary.json"
        
        if not summary_file.exists():
            raise FileNotFoundError(f"No validation summary found at {summary_file}")
            
        with open(summary_file, 'r') as f:
            return json.load(f)
            
    def encode_image_base64(self, image_path: Path) -> str:
        """Encode image as base64 for embedding in HTML."""
        if not image_path.exists():
            return ""
            
        with open(image_path, 'rb') as f:
            image_data = f.read()
            
        return base64.b64encode(image_data).decode('utf-8')
        
    def generate_summary_section(self, results: Dict[str, Any]) -> str:
        """Generate summary section HTML."""
        total = results['total_traces']
        passed = results['passed']
        warnings = results['warnings']
        failed = results['failed']
        success_rate = results['success_rate']
        
        # Status color
        if success_rate == 100:
            status_class = "success"
            status_icon = "✅"
        elif success_rate >= 80:
            status_class = "warning"
            status_icon = "⚠️"
        else:
            status_class = "error"
            status_icon = "❌"
            
        return f"""
        <div class="summary-section">
            <h2>Validation Summary</h2>
            <div class="summary-stats">
                <div class="stat-card {status_class}">
                    <div class="stat-icon">{status_icon}</div>
                    <div class="stat-content">
                        <div class="stat-value">{success_rate}%</div>
                        <div class="stat-label">Success Rate</div>
                    </div>
                </div>
                <div class="stat-card">
                    <div class="stat-icon">📊</div>
                    <div class="stat-content">
                        <div class="stat-value">{total}</div>
                        <div class="stat-label">Total Traces</div>
                    </div>
                </div>
                <div class="stat-card success">
                    <div class="stat-icon">✅</div>
                    <div class="stat-content">
                        <div class="stat-value">{passed}</div>
                        <div class="stat-label">Passed</div>
                    </div>
                </div>
                <div class="stat-card warning">
                    <div class="stat-icon">⚠️</div>
                    <div class="stat-content">
                        <div class="stat-value">{warnings}</div>
                        <div class="stat-label">Warnings</div>
                    </div>
                </div>
                <div class="stat-card error">
                    <div class="stat-icon">❌</div>
                    <div class="stat-content">
                        <div class="stat-value">{failed}</div>
                        <div class="stat-label">Failed</div>
                    </div>
                </div>
            </div>
        </div>
        """
        
    def generate_trace_detail(self, trace: Dict[str, Any]) -> str:
        """Generate detailed trace validation result HTML."""
        status = trace['overall_status']
        status_icons = {'pass': '✅', 'warning': '⚠️', 'fail': '❌'}
        status_colors = {'pass': 'success', 'warning': 'warning', 'fail': 'error'}
        
        # Basic info
        html = f"""
        <div class="trace-detail {status_colors[status]}">
            <h3>
                {status_icons[status]} {trace['trace_name']}
                <span class="status-badge {status_colors[status]}">{status.upper()}</span>
            </h3>
            
            <div class="trace-info">
                <div class="info-grid">
                    <div class="info-item">
                        <strong>File:</strong> {Path(trace['file_path']).name}
                    </div>
                    <div class="info-item">
                        <strong>Size:</strong> {trace['file_size']:,} bytes
                    </div>
                    <div class="info-item">
                        <strong>Schema Valid:</strong> {'✅' if trace['schema_valid'] else '❌'}
                    </div>
                    <div class="info-item">
                        <strong>Hash Valid:</strong> {'✅' if trace['hash_valid'] else '❌'}
                    </div>
                    <div class="info-item">
                        <strong>Replay Success:</strong> {'✅' if trace['replay_success'] else '❌'}
                    </div>
                    <div class="info-item">
                        <strong>Frames Generated:</strong> {trace['frames_generated']}
                    </div>
                </div>
            </div>
        """
        
        # Errors
        if trace['errors']:
            html += "<div class='errors-section'><h4>Errors:</h4><ul>"
            for error in trace['errors']:
                html += f"<li class='error-item'>❌ {error}</li>"
            html += "</ul></div>"
            
        # Warnings
        if trace['warnings']:
            html += "<div class='warnings-section'><h4>Warnings:</h4><ul>"
            for warning in trace['warnings']:
                html += f"<li class='warning-item'>⚠️ {warning}</li>"
            html += "</ul></div>"
            
        # Visual comparisons
        if trace['visual_comparisons']:
            html += self.generate_visual_comparisons(trace['trace_name'], trace['visual_comparisons'])
            
        html += "</div>"
        return html
        
    def generate_visual_comparisons(self, trace_name: str, comparisons: List[Dict]) -> str:
        """Generate visual comparison section."""
        html = "<div class='visual-comparisons'><h4>Visual Frame Comparisons:</h4>"
        
        for comp in comparisons:
            status_icon = {
                'match': '✅',
                'mismatch': '❌', 
                'no_reference': '❓',
                'error': '💥'
            }.get(comp['status'], '❓')
            
            frame_name = Path(comp['frame_path']).name
            
            html += f"""
            <div class='comparison-item'>
                <div class='comparison-header'>
                    <span class='frame-name'>{frame_name}</span>
                    <span class='comparison-status'>{status_icon} {comp['status'].replace('_', ' ').title()}</span>
            """
            
            if comp['similarity_score'] is not None:
                html += f"<span class='similarity-score'>Similarity: {comp['similarity_score']:.1%}</span>"
                
            html += "</div>"
            
            # Try to embed frame images if they exist
            frame_path = Path(comp['frame_path'])
            if frame_path.exists() and frame_path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
                try:
                    frame_b64 = self.encode_image_base64(frame_path)
                    html += f"<div class='frame-image'><img src='data:image/png;base64,{frame_b64}' alt='Generated frame' /></div>"
                except:
                    html += "<div class='frame-image'>Failed to load frame image</div>"
                    
            html += "</div>"
            
        html += "</div>"
        return html
        
    def generate_failed_traces_section(self, failed_traces: List[Dict]) -> str:
        """Generate section for failed traces summary."""
        if not failed_traces:
            return "<div class='no-failures'>🎉 No traces failed validation!</div>"
            
        html = """
        <div class="failed-traces-section">
            <h2>❌ Failed Traces</h2>
            <div class="failed-traces-list">
        """
        
        for trace in failed_traces:
            html += f"""
            <div class="failed-trace-item">
                <div class="trace-name">📄 {trace['name']}</div>
                <div class="trace-error">{trace['error']}</div>
            </div>
            """
            
        html += "</div></div>"
        return html
        
    def generate_html_report(self, results: Dict[str, Any]) -> str:
        """Generate complete HTML report."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")
        
        # Build sections
        summary_html = self.generate_summary_section(results)
        failed_html = self.generate_failed_traces_section(results.get('failed_traces', []))
        
        # Detailed results
        details_html = "<div class='trace-details'><h2>Detailed Results</h2>"
        for trace in results.get('detailed_results', []):
            details_html += self.generate_trace_detail(trace)
        details_html += "</div>"
        
        # Complete HTML document
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trace Validation Report - {timestamp}</title>
    <style>
        {self.get_css_styles()}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🔍 Trace Validation Report</h1>
            <p class="timestamp">Generated: {timestamp}</p>
        </header>
        
        {summary_html}
        {failed_html}
        {details_html}
        
        <footer>
            <p>Generated by GitHub Actions Nightly Trace Validation</p>
        </footer>
    </div>
</body>
</html>
        """
        
        return html
        
    def get_css_styles(self) -> str:
        """Return CSS styles for the HTML report."""
        return """
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            color: #333;
            background: #f5f5f5;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        
        header {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 30px;
            text-align: center;
        }
        
        h1 {
            color: #2c3e50;
            margin-bottom: 10px;
        }
        
        .timestamp {
            color: #7f8c8d;
            font-size: 14px;
        }
        
        .summary-section {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        
        .summary-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        
        .stat-card {
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            display: flex;
            align-items: center;
            border-left: 4px solid #ddd;
        }
        
        .stat-card.success { border-left-color: #28a745; }
        .stat-card.warning { border-left-color: #ffc107; }
        .stat-card.error { border-left-color: #dc3545; }
        
        .stat-icon {
            font-size: 24px;
            margin-right: 15px;
        }
        
        .stat-value {
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
        }
        
        .stat-label {
            font-size: 14px;
            color: #7f8c8d;
        }
        
        .failed-traces-section, .trace-details {
            background: white;
            padding: 30px;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 30px;
        }
        
        .no-failures {
            text-align: center;
            font-size: 18px;
            color: #28a745;
            padding: 20px;
            background: #d4edda;
            border-radius: 6px;
        }
        
        .failed-trace-item {
            background: #f8d7da;
            border: 1px solid #f5c6cb;
            border-radius: 6px;
            padding: 15px;
            margin-bottom: 10px;
        }
        
        .trace-name {
            font-weight: bold;
            color: #721c24;
            margin-bottom: 5px;
        }
        
        .trace-error {
            color: #856404;
            font-size: 14px;
        }
        
        .trace-detail {
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            border-left: 4px solid #ddd;
        }
        
        .trace-detail.success { 
            background: #d4edda; 
            border-left-color: #28a745; 
        }
        .trace-detail.warning { 
            background: #fff3cd; 
            border-left-color: #ffc107; 
        }
        .trace-detail.error { 
            background: #f8d7da; 
            border-left-color: #dc3545; 
        }
        
        .trace-detail h3 {
            display: flex;
            align-items: center;
            gap: 10px;
            margin-bottom: 15px;
        }
        
        .status-badge {
            background: #6c757d;
            color: white;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 12px;
            margin-left: auto;
        }
        
        .status-badge.success { background: #28a745; }
        .status-badge.warning { background: #ffc107; color: #000; }
        .status-badge.error { background: #dc3545; }
        
        .info-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
            margin-bottom: 15px;
        }
        
        .info-item {
            padding: 8px;
            background: rgba(255,255,255,0.6);
            border-radius: 4px;
            font-size: 14px;
        }
        
        .errors-section, .warnings-section {
            margin-top: 15px;
        }
        
        .errors-section h4 {
            color: #dc3545;
        }
        
        .warnings-section h4 {
            color: #ffc107;
        }
        
        .error-item {
            color: #721c24;
            margin-bottom: 5px;
        }
        
        .warning-item {
            color: #856404;
            margin-bottom: 5px;
        }
        
        .visual-comparisons {
            margin-top: 20px;
        }
        
        .comparison-item {
            background: rgba(255,255,255,0.8);
            border-radius: 6px;
            padding: 15px;
            margin-bottom: 10px;
        }
        
        .comparison-header {
            display: flex;
            align-items: center;
            gap: 15px;
            margin-bottom: 10px;
        }
        
        .frame-name {
            font-weight: bold;
        }
        
        .frame-image img {
            max-width: 200px;
            max-height: 200px;
            border: 2px solid #ddd;
            border-radius: 4px;
        }
        
        footer {
            text-align: center;
            color: #7f8c8d;
            font-size: 14px;
            padding: 20px;
        }
        
        @media (max-width: 768px) {
            .container {
                padding: 10px;
            }
            
            .summary-stats {
                grid-template-columns: 1fr;
            }
        }
        """

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate HTML validation report")
    parser.add_argument('--results-dir', required=True, help='Directory containing validation results')
    parser.add_argument('--output', required=True, help='Output HTML file path')
    
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    output_file = Path(args.output)
    
    if not results_dir.exists():
        print(f"Error: Results directory not found: {results_dir}")
        return 1
        
    try:
        # Generate report
        generator = ValidationReportGenerator(results_dir)
        results = generator.load_validation_results()
        html_content = generator.generate_html_report(results)
        
        # Write HTML file
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        print(f"Validation report generated: {output_file}")
        return 0
        
    except Exception as e:
        print(f"Error generating report: {e}")
        return 1

if __name__ == '__main__':
    exit(main())