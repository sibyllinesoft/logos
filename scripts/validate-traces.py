#!/usr/bin/env python3
"""
Comprehensive Trace Validation Script for GitHub Actions

This script performs comprehensive validation of ARC traces including:
- Trace integrity validation using existing validator
- Replay trace generation with PNG frame capture
- Visual comparison against reference frames
- Asset dependency validation
- Summary report generation

Usage:
    python scripts/validate-traces.py --manifest traces/showcase/manifest.json --output-dir validation-output
"""

import argparse
import json
import logging
import hashlib
import sys
import subprocess
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
import structlog

# Import existing validator
sys.path.append(str(Path(__file__).parent))
from validate_trace import TraceValidator, ValidationResult

@dataclass
class VisualComparisonResult:
    """Result of visual frame comparison."""
    trace_name: str
    frame_path: str
    reference_path: Optional[str]
    similarity_score: Optional[float]
    diff_pixels: Optional[int]
    status: str  # 'match', 'mismatch', 'no_reference', 'error'
    error_message: Optional[str] = None

@dataclass
class ReplayResult:
    """Result of trace replay."""
    trace_name: str
    success: bool
    frames_generated: int
    output_dir: str
    error_message: Optional[str] = None
    duration_seconds: Optional[float] = None

@dataclass
class TraceValidationSummary:
    """Comprehensive validation summary."""
    trace_name: str
    file_path: str
    file_size: int
    
    # Basic validation
    schema_valid: bool
    hash_valid: bool
    
    # Replay validation
    replay_success: bool
    frames_generated: int
    
    # Visual validation
    visual_comparisons: List[VisualComparisonResult]
    
    # Overall status
    overall_status: str  # 'pass', 'fail', 'warning'
    errors: List[str]
    warnings: List[str]

class ComprehensiveTraceValidator:
    """Comprehensive trace validation with replay and visual comparison."""
    
    def __init__(self, output_dir: Path, reference_dir: Path, log_level: str = "INFO"):
        self.output_dir = output_dir
        self.reference_dir = reference_dir
        self.frames_dir = output_dir / "frames"
        self.reports_dir = output_dir / "reports"
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        logging.basicConfig(level=getattr(logging, log_level))
        self.logger = structlog.get_logger(__name__)
        
        # Initialize validators
        self.trace_validator = TraceValidator(verbose=True)
        
        # Track results
        self.validation_summaries: List[TraceValidationSummary] = []
        
    def validate_manifest(self, manifest_path: Path) -> Dict[str, Any]:
        """Load and validate manifest file."""
        try:
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
                
            # Basic manifest validation
            required_fields = ['traces', 'generated_at', 'summary']
            for field in required_fields:
                if field not in manifest:
                    raise ValueError(f"Missing required field in manifest: {field}")
                    
            traces = manifest.get('traces', [])
            if not traces:
                raise ValueError("No traces found in manifest")
                
            self.logger.info(f"Loaded manifest with {len(traces)} traces")
            return manifest
            
        except Exception as e:
            self.logger.error(f"Failed to load manifest: {e}")
            raise
            
    def replay_trace(self, trace_path: Path, output_dir: Path) -> ReplayResult:
        """Replay a trace and generate PNG frames."""
        trace_name = trace_path.stem
        start_time = Path(__file__).stat().st_mtime  # Simple timing
        
        try:
            # Create output directory for this trace
            trace_output_dir = output_dir / trace_name
            trace_output_dir.mkdir(parents=True, exist_ok=True)
            
            # Build replay command - use existing replay system or create mock frames
            # For now, create mock replay that just creates some test frames
            replay_cmd = [
                sys.executable, "scripts/mock_replay.py",  # Mock replay script
                "--trace-file", str(trace_path),
                "--output-dir", str(trace_output_dir),
                "--frame-format", "png"
            ]
            
            self.logger.info(f"Replaying trace: {trace_name}")
            self.logger.debug(f"Replay command: {' '.join(replay_cmd)}")
            
            # Run replay with timeout
            result = subprocess.run(
                replay_cmd,
                capture_output=True,
                text=True,
                timeout=300,  # 5 minute timeout
                cwd=Path(__file__).parent.parent
            )
            
            end_time = Path(__file__).stat().st_mtime
            duration = end_time - start_time
            
            if result.returncode != 0:
                error_msg = f"Replay failed: {result.stderr}"
                self.logger.error(error_msg)
                return ReplayResult(
                    trace_name=trace_name,
                    success=False,
                    frames_generated=0,
                    output_dir=str(trace_output_dir),
                    error_message=error_msg,
                    duration_seconds=duration
                )
                
            # Count generated frames
            frame_files = list(trace_output_dir.glob("*.png"))
            frames_generated = len(frame_files)
            
            self.logger.info(f"Successfully replayed {trace_name}: {frames_generated} frames")
            
            return ReplayResult(
                trace_name=trace_name,
                success=True,
                frames_generated=frames_generated,
                output_dir=str(trace_output_dir),
                duration_seconds=duration
            )
            
        except subprocess.TimeoutExpired:
            error_msg = f"Replay timeout after 300 seconds"
            self.logger.error(error_msg)
            return ReplayResult(
                trace_name=trace_name,
                success=False,
                frames_generated=0,
                output_dir=str(trace_output_dir),
                error_message=error_msg
            )
        except Exception as e:
            error_msg = f"Replay error: {str(e)}"
            self.logger.error(error_msg)
            return ReplayResult(
                trace_name=trace_name,
                success=False,
                frames_generated=0,
                output_dir="",
                error_message=error_msg
            )
            
    def compare_frames(self, trace_name: str, frames_dir: Path) -> List[VisualComparisonResult]:
        """Compare generated frames against reference frames."""
        comparisons = []
        
        # Get all generated frames
        frame_files = sorted(frames_dir.glob("*.png"))
        
        for frame_file in frame_files:
            frame_name = frame_file.name
            reference_file = self.reference_dir / trace_name / frame_name
            
            comparison = VisualComparisonResult(
                trace_name=trace_name,
                frame_path=str(frame_file),
                reference_path=str(reference_file) if reference_file.exists() else None,
                similarity_score=None,
                diff_pixels=None,
                status='no_reference'
            )
            
            if reference_file.exists():
                try:
                    # Use ImageChops or OpenCV for comparison
                    similarity_score, diff_pixels = self._compare_images(frame_file, reference_file)
                    
                    comparison.similarity_score = similarity_score
                    comparison.diff_pixels = diff_pixels
                    
                    # Determine status based on similarity
                    if similarity_score >= 0.95:  # 95% similarity threshold
                        comparison.status = 'match'
                    else:
                        comparison.status = 'mismatch'
                        
                except Exception as e:
                    comparison.status = 'error'
                    comparison.error_message = str(e)
                    self.logger.error(f"Frame comparison error: {e}")
                    
            comparisons.append(comparison)
            
        return comparisons
        
    def _compare_images(self, img1_path: Path, img2_path: Path) -> Tuple[float, int]:
        """Compare two images and return similarity score and diff pixels."""
        try:
            # Try using Pillow for basic comparison
            from PIL import Image, ImageChops
            import numpy as np
            
            img1 = Image.open(img1_path).convert('RGB')
            img2 = Image.open(img2_path).convert('RGB')
            
            # Ensure same size
            if img1.size != img2.size:
                img2 = img2.resize(img1.size)
                
            # Calculate difference
            diff = ImageChops.difference(img1, img2)
            diff_array = np.array(diff)
            
            # Count different pixels
            diff_pixels = np.sum(np.any(diff_array > 10, axis=2))  # Threshold for "different"
            total_pixels = diff_array.shape[0] * diff_array.shape[1]
            
            # Calculate similarity score
            similarity_score = 1.0 - (diff_pixels / total_pixels)
            
            return similarity_score, int(diff_pixels)
            
        except ImportError:
            # Fallback: basic file hash comparison
            hash1 = self._file_hash(img1_path)
            hash2 = self._file_hash(img2_path)
            
            if hash1 == hash2:
                return 1.0, 0
            else:
                return 0.0, -1  # Can't count pixels without image libraries
                
    def _file_hash(self, file_path: Path) -> str:
        """Calculate SHA256 hash of a file."""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256_hash.update(chunk)
        return sha256_hash.hexdigest()
        
    def validate_trace_comprehensive(self, trace_info: Dict[str, Any], base_path: Path, skip_visual: bool = False) -> TraceValidationSummary:
        """Perform comprehensive validation of a single trace."""
        trace_name = trace_info.get('task_id', 'unknown')
        file_name = trace_info.get('file', '')
        trace_path = base_path / file_name
        
        self.logger.info(f"Validating trace: {trace_name}")
        
        # Initialize summary
        summary = TraceValidationSummary(
            trace_name=trace_name,
            file_path=str(trace_path),
            file_size=trace_info.get('file_size', 0),
            schema_valid=False,
            hash_valid=False,
            replay_success=False,
            frames_generated=0,
            visual_comparisons=[],
            overall_status='fail',
            errors=[],
            warnings=[]
        )
        
        # 1. Basic trace validation
        try:
            basic_result = self.trace_validator.validate_file(str(trace_path))
            summary.schema_valid = basic_result.valid
            
            if not basic_result.valid:
                summary.errors.extend(basic_result.errors)
            if basic_result.warnings:
                summary.warnings.extend(basic_result.warnings)
                
            # 2. Hash validation against manifest
            expected_hash = trace_info.get('file_hash', '')
            actual_hash = self._file_hash(trace_path)
            
            if expected_hash == actual_hash:
                summary.hash_valid = True
            else:
                summary.errors.append(f"File hash mismatch: expected {expected_hash}, got {actual_hash}")
                
        except Exception as e:
            summary.errors.append(f"Basic validation failed: {str(e)}")
            
        # 3. Replay validation
        if summary.schema_valid:
            try:
                replay_result = self.replay_trace(trace_path, self.frames_dir)
                summary.replay_success = replay_result.success
                summary.frames_generated = replay_result.frames_generated
                
                if not replay_result.success and replay_result.error_message:
                    summary.errors.append(f"Replay failed: {replay_result.error_message}")
                    
            except Exception as e:
                summary.errors.append(f"Replay validation failed: {str(e)}")
                
        # 4. Visual comparison (if replay succeeded and not skipping)
        if summary.replay_success and not skip_visual:
            try:
                trace_frames_dir = self.frames_dir / trace_name
                if trace_frames_dir.exists():
                    summary.visual_comparisons = self.compare_frames(trace_name, trace_frames_dir)
                    
                    # Check for visual mismatches
                    mismatches = [c for c in summary.visual_comparisons if c.status == 'mismatch']
                    if mismatches:
                        summary.warnings.append(f"Visual mismatches in {len(mismatches)} frames")
                        
            except Exception as e:
                summary.errors.append(f"Visual comparison failed: {str(e)}")
                
        # 5. Determine overall status
        if summary.errors:
            summary.overall_status = 'fail'
        elif summary.warnings:
            summary.overall_status = 'warning'
        else:
            summary.overall_status = 'pass'
            
        return summary
        
    def validate_all_traces(self, manifest_path: Path, trace_filter: Optional[str] = None, skip_visual: bool = False) -> Dict[str, Any]:
        """Validate all traces from manifest."""
        self.logger.info("Starting comprehensive trace validation")
        
        # Load manifest
        manifest = self.validate_manifest(manifest_path)
        traces = manifest['traces']
        base_path = manifest_path.parent
        
        # Filter traces if requested
        if trace_filter:
            traces = [t for t in traces if trace_filter.lower() in t.get('task_id', '').lower()]
            self.logger.info(f"Filtered to {len(traces)} traces matching '{trace_filter}'")
            
        # Validate each trace
        for trace_info in traces:
            try:
                summary = self.validate_trace_comprehensive(trace_info, base_path, skip_visual)
                self.validation_summaries.append(summary)
            except Exception as e:
                self.logger.error(f"Failed to validate trace {trace_info.get('task_id', 'unknown')}: {e}")
                
        # Generate summary report
        return self.generate_final_report()
        
    def generate_final_report(self) -> Dict[str, Any]:
        """Generate final validation report."""
        total_traces = len(self.validation_summaries)
        passed = len([s for s in self.validation_summaries if s.overall_status == 'pass'])
        warnings = len([s for s in self.validation_summaries if s.overall_status == 'warning'])
        failed = len([s for s in self.validation_summaries if s.overall_status == 'fail'])
        
        success_rate = (passed / total_traces * 100) if total_traces > 0 else 0
        
        report = {
            'validation_timestamp': Path(__file__).stat().st_mtime,
            'total_traces': total_traces,
            'passed': passed,
            'warnings': warnings,
            'failed': failed,
            'success_rate': round(success_rate, 2),
            'failed_traces': [
                {
                    'name': s.trace_name,
                    'error': '; '.join(s.errors[:3])  # First 3 errors
                }
                for s in self.validation_summaries if s.overall_status == 'fail'
            ],
            'detailed_results': [asdict(s) for s in self.validation_summaries]
        }
        
        # Write detailed report
        summary_file = self.reports_dir / 'summary.json'
        with open(summary_file, 'w') as f:
            json.dump(report, f, indent=2)
            
        self.logger.info(f"Validation complete: {passed}/{total_traces} passed ({success_rate:.1f}%)")
        
        return report

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Comprehensive trace validation")
    parser.add_argument('--manifest', required=True, help='Path to trace manifest.json')
    parser.add_argument('--output-dir', required=True, help='Output directory for validation results')
    parser.add_argument('--reference-dir', required=True, help='Directory containing reference frames')
    parser.add_argument('--filter', help='Filter traces by name pattern')
    parser.add_argument('--skip-visual-comparison', action='store_true', help='Skip visual frame comparison')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup paths
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    reference_dir = Path(args.reference_dir)
    
    if not manifest_path.exists():
        print(f"Error: Manifest file not found: {manifest_path}")
        sys.exit(2)
        
    # Run validation
    validator = ComprehensiveTraceValidator(output_dir, reference_dir, args.log_level)
    
    try:
        report = validator.validate_all_traces(
            manifest_path, 
            args.filter, 
            args.skip_visual_comparison
        )
        
        # Set GitHub Actions output variables
        import os
        if 'GITHUB_OUTPUT' in os.environ:
            with open(os.environ['GITHUB_OUTPUT'], 'a') as f:
                f.write(f"status={'success' if report['failed'] == 0 else 'failure'}\n")
                f.write(f"failed-traces={json.dumps(report['failed_traces'])}\n")
                
        # Exit with appropriate code
        if report['failed'] > 0:
            print(f"Validation failed: {report['failed']}/{report['total_traces']} traces failed")
            sys.exit(1)
        else:
            print(f"Validation successful: {report['passed']}/{report['total_traces']} traces passed")
            sys.exit(0)
            
    except Exception as e:
        print(f"Validation error: {e}")
        sys.exit(2)

if __name__ == '__main__':
    main()