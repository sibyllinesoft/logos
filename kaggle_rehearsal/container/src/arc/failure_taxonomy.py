"""
Failure Taxonomy for ARC LLM Run Analysis

This module provides structured analysis and classification of LLM failures
on ARC tasks, with annotated frame extraction for each failure mode.

Failure Modes Tracked:
1. Greedy Commit - Premature solution commitment without exploration
2. Size Non-Generalization - Failure to generalize to different grid sizes
3. Decoy Lock-In - Getting trapped by misleading patterns/distractors
4. Under-Segmentation - Insufficient grid region analysis
5. Over-Segmentation - Excessive grid decomposition leading to noise
"""

import json
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Any
import hashlib
import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

class FailureMode(Enum):
    """Enumeration of primary failure modes in ARC LLM reasoning."""
    GREEDY_COMMIT = "greedy_commit"
    SIZE_NON_GENERALIZATION = "size_non_generalization" 
    DECOY_LOCK_IN = "decoy_lock_in"
    UNDER_SEGMENTATION = "under_segmentation"
    OVER_SEGMENTATION = "over_segmentation"

@dataclass
class AnnotatedFrame:
    """A single annotated frame showing evidence of a failure mode."""
    tick: int
    grid_state: List[List[int]]
    explanation: str
    evidence_markers: List[Dict[str, Any]]  # Visual annotations
    confidence: float  # 0.0 to 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'tick': self.tick,
            'grid_state': self.grid_state,
            'explanation': self.explanation,
            'evidence_markers': self.evidence_markers,
            'confidence': self.confidence
        }

@dataclass
class FailureAnalysis:
    """Complete analysis of a specific failure mode occurrence."""
    failure_mode: FailureMode
    task_id: str
    trace_file: str
    annotated_frame: AnnotatedFrame
    contributing_factors: List[str]
    severity: float  # 0.0 to 1.0
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'failure_mode': self.failure_mode.value,
            'task_id': self.task_id,
            'trace_file': self.trace_file,
            'annotated_frame': self.annotated_frame.to_dict(),
            'contributing_factors': self.contributing_factors,
            'severity': self.severity,
            'timestamp': self.timestamp
        }

class FailureTaxonomyAnalyzer:
    """Analyzes LLM traces and classifies failure modes with evidence."""
    
    def __init__(self):
        self.failure_patterns = self._initialize_failure_patterns()
        self.analysis_history: List[FailureAnalysis] = []
    
    def _initialize_failure_patterns(self) -> Dict[FailureMode, Dict]:
        """Initialize patterns for detecting each failure mode."""
        return {
            FailureMode.GREEDY_COMMIT: {
                'description': 'Premature commitment to solution without sufficient exploration',
                'indicators': [
                    'solution_attempts < 3',
                    'exploration_time < 10_ticks', 
                    'alternative_hypotheses == 0',
                    'confidence_spike_early'
                ],
                'grid_markers': ['hasty_fill', 'incomplete_pattern_check']
            },
            FailureMode.SIZE_NON_GENERALIZATION: {
                'description': 'Pattern learned on training size fails on test size',
                'indicators': [
                    'train_grid_size != test_grid_size',
                    'pattern_works_on_train',
                    'pattern_fails_on_test',
                    'no_size_adaptation'
                ],
                'grid_markers': ['size_mismatch', 'pattern_boundary_error']
            },
            FailureMode.DECOY_LOCK_IN: {
                'description': 'Getting trapped by misleading patterns or distractors',
                'indicators': [
                    'attention_to_irrelevant_patterns',
                    'ignores_true_pattern',
                    'confidence_in_wrong_pattern',
                    'failure_to_abandon_hypothesis'
                ],
                'grid_markers': ['distractor_focus', 'missed_core_pattern']
            },
            FailureMode.UNDER_SEGMENTATION: {
                'description': 'Insufficient analysis of distinct grid regions',
                'indicators': [
                    'regions_analyzed < optimal_regions',
                    'missing_region_boundaries',
                    'global_pattern_missed',
                    'insufficient_decomposition'
                ],
                'grid_markers': ['missed_boundary', 'unanalyzed_region']
            },
            FailureMode.OVER_SEGMENTATION: {
                'description': 'Excessive grid decomposition leading to noise',
                'indicators': [
                    'regions_analyzed > grid_cells / 4',
                    'micro_pattern_focus',
                    'lost_macro_structure',
                    'excessive_decomposition'
                ],
                'grid_markers': ['micro_focus', 'lost_structure']
            }
        }
    
    def analyze_trace(self, trace_data: Dict, task_id: str, trace_file: str) -> List[FailureAnalysis]:
        """Analyze a trace for all failure modes and return findings."""
        analyses = []
        
        for failure_mode in FailureMode:
            analysis = self._analyze_failure_mode(trace_data, failure_mode, task_id, trace_file)
            if analysis:
                analyses.append(analysis)
                
        self.analysis_history.extend(analyses)
        return analyses
    
    def _analyze_failure_mode(self, trace_data: Dict, failure_mode: FailureMode, 
                            task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Analyze trace for a specific failure mode."""
        
        # Extract trace components
        frames = trace_data.get('frames', [])
        metadata = trace_data.get('meta', {})
        
        if not frames:
            return None
            
        # Apply failure mode specific analysis
        if failure_mode == FailureMode.GREEDY_COMMIT:
            return self._analyze_greedy_commit(frames, metadata, task_id, trace_file)
        elif failure_mode == FailureMode.SIZE_NON_GENERALIZATION:
            return self._analyze_size_non_generalization(frames, metadata, task_id, trace_file)
        elif failure_mode == FailureMode.DECOY_LOCK_IN:
            return self._analyze_decoy_lock_in(frames, metadata, task_id, trace_file)
        elif failure_mode == FailureMode.UNDER_SEGMENTATION:
            return self._analyze_under_segmentation(frames, metadata, task_id, trace_file)
        elif failure_mode == FailureMode.OVER_SEGMENTATION:
            return self._analyze_over_segmentation(frames, metadata, task_id, trace_file)
            
        return None
    
    def _analyze_greedy_commit(self, frames: List[Dict], metadata: Dict, 
                             task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Detect greedy commit failure mode."""
        
        # Check for signs of premature commitment
        total_ticks = len(frames)
        first_solution_tick = None
        exploration_phase_length = 0
        
        for i, frame in enumerate(frames):
            if 'solution_attempt' in frame.get('action_type', ''):
                first_solution_tick = i
                break
            if frame.get('action_type') in ['explore', 'analyze', 'hypothesis']:
                exploration_phase_length += 1
        
        # Greedy commit indicators
        is_greedy = (
            first_solution_tick is not None and 
            first_solution_tick < total_ticks * 0.3 and  # Solution attempt in first 30%
            exploration_phase_length < 5  # Very little exploration
        )
        
        if not is_greedy:
            return None
            
        # Find best annotated frame (moment of premature commitment)
        commit_frame_idx = first_solution_tick or len(frames) // 3
        commit_frame = frames[commit_frame_idx]
        
        annotated_frame = AnnotatedFrame(
            tick=commit_frame_idx,
            grid_state=commit_frame.get('grid_state', []),
            explanation=f"Greedy commitment at tick {commit_frame_idx}: Solution attempt made with only {exploration_phase_length} ticks of exploration",
            evidence_markers=[
                {
                    'type': 'hasty_fill',
                    'coordinates': self._find_hasty_fill_regions(commit_frame),
                    'description': 'Regions filled without adequate exploration'
                }
            ],
            confidence=0.8 if exploration_phase_length <= 2 else 0.6
        )
        
        return FailureAnalysis(
            failure_mode=FailureMode.GREEDY_COMMIT,
            task_id=task_id,
            trace_file=trace_file,
            annotated_frame=annotated_frame,
            contributing_factors=[
                f"Exploration phase only {exploration_phase_length} ticks",
                f"First solution attempt at tick {first_solution_tick}",
                "Insufficient hypothesis generation"
            ],
            severity=0.7,
            timestamp=datetime.datetime.now().isoformat()
        )
    
    def _analyze_size_non_generalization(self, frames: List[Dict], metadata: Dict,
                                       task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Detect size non-generalization failure mode."""
        
        # Extract grid dimensions from trace
        train_size = None
        test_size = None
        
        for frame in frames:
            grid_state = frame.get('grid_state', [])
            if grid_state:
                current_size = (len(grid_state), len(grid_state[0]) if grid_state else 0)
                if train_size is None:
                    train_size = current_size
                elif current_size != train_size:
                    test_size = current_size
                    break
        
        # Check if size changed and pattern failed
        if train_size is None or test_size is None or train_size == test_size:
            return None
            
        # Look for evidence of pattern working on train but failing on test
        pattern_success_train = self._check_pattern_success(frames[:len(frames)//2])
        pattern_success_test = self._check_pattern_success(frames[len(frames)//2:])
        
        if pattern_success_train and not pattern_success_test:
            # Find frame where size change caused failure
            size_change_tick = len(frames) // 2
            failure_frame = frames[min(size_change_tick + 5, len(frames) - 1)]
            
            annotated_frame = AnnotatedFrame(
                tick=size_change_tick,
                grid_state=failure_frame.get('grid_state', []),
                explanation=f"Size non-generalization: Pattern worked on {train_size} grid but failed on {test_size} grid",
                evidence_markers=[
                    {
                        'type': 'size_mismatch',
                        'coordinates': self._find_size_mismatch_regions(failure_frame, train_size, test_size),
                        'description': f'Pattern boundary error due to size change {train_size} → {test_size}'
                    }
                ],
                confidence=0.9
            )
            
            return FailureAnalysis(
                failure_mode=FailureMode.SIZE_NON_GENERALIZATION,
                task_id=task_id,
                trace_file=trace_file,
                annotated_frame=annotated_frame,
                contributing_factors=[
                    f"Grid size change: {train_size} → {test_size}",
                    "Pattern worked on training examples",
                    "Pattern failed on different sized test grid"
                ],
                severity=0.8,
                timestamp=datetime.datetime.now().isoformat()
            )
        
        return None
    
    def _analyze_decoy_lock_in(self, frames: List[Dict], metadata: Dict,
                             task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Detect decoy lock-in failure mode."""
        
        # Look for patterns where agent focuses on irrelevant features
        attention_patterns = []
        
        for i, frame in enumerate(frames):
            if 'attention' in frame or 'focus' in frame:
                attention_patterns.append((i, frame.get('attention', frame.get('focus'))))
        
        # Simple heuristic: if agent spends >50% time on same pattern and fails
        if len(attention_patterns) > 10:
            pattern_focus = {}
            for tick, pattern in attention_patterns:
                pattern_key = str(pattern)
                pattern_focus[pattern_key] = pattern_focus.get(pattern_key, 0) + 1
            
            dominant_pattern = max(pattern_focus, key=pattern_focus.get)
            dominant_focus_ratio = pattern_focus[dominant_pattern] / len(attention_patterns)
            
            # Check if final result suggests this pattern was wrong
            final_frame = frames[-1]
            task_success = final_frame.get('success', False) or final_frame.get('solved', False)
            
            if dominant_focus_ratio > 0.5 and not task_success:
                # Find representative frame showing decoy focus
                decoy_tick = None
                for tick, pattern in attention_patterns:
                    if str(pattern) == dominant_pattern:
                        decoy_tick = tick
                        break
                
                if decoy_tick is not None:
                    decoy_frame = frames[decoy_tick]
                    
                    annotated_frame = AnnotatedFrame(
                        tick=decoy_tick,
                        grid_state=decoy_frame.get('grid_state', []),
                        explanation=f"Decoy lock-in: {dominant_focus_ratio:.1%} of attention on misleading pattern",
                        evidence_markers=[
                            {
                                'type': 'distractor_focus',
                                'coordinates': self._find_distractor_regions(decoy_frame),
                                'description': 'Agent locked onto misleading pattern'
                            }
                        ],
                        confidence=0.7
                    )
                    
                    return FailureAnalysis(
                        failure_mode=FailureMode.DECOY_LOCK_IN,
                        task_id=task_id,
                        trace_file=trace_file,
                        annotated_frame=annotated_frame,
                        contributing_factors=[
                            f"Focused on single pattern {dominant_focus_ratio:.1%} of time",
                            "Failed to achieve task success",
                            "Insufficient pattern abandonment"
                        ],
                        severity=0.6,
                        timestamp=datetime.datetime.now().isoformat()
                    )
        
        return None
    
    def _analyze_under_segmentation(self, frames: List[Dict], metadata: Dict,
                                  task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Detect under-segmentation failure mode."""
        
        # Count regions analyzed vs optimal
        regions_analyzed = set()
        grid_size = None
        
        for frame in frames:
            grid_state = frame.get('grid_state', [])
            if grid_state and grid_size is None:
                grid_size = (len(grid_state), len(grid_state[0]) if grid_state else 0)
            
            # Track regions that got attention
            if 'region_analysis' in frame:
                for region in frame['region_analysis']:
                    regions_analyzed.add(tuple(region))
        
        if grid_size:
            total_cells = grid_size[0] * grid_size[1]
            optimal_regions = max(4, min(total_cells // 9, 16))  # Heuristic
            
            if len(regions_analyzed) < optimal_regions * 0.6:  # < 60% of optimal
                # Find frame showing insufficient segmentation
                mid_frame_idx = len(frames) // 2
                mid_frame = frames[mid_frame_idx]
                
                annotated_frame = AnnotatedFrame(
                    tick=mid_frame_idx,
                    grid_state=mid_frame.get('grid_state', []),
                    explanation=f"Under-segmentation: Only {len(regions_analyzed)} regions analyzed vs optimal ~{optimal_regions}",
                    evidence_markers=[
                        {
                            'type': 'unanalyzed_region',
                            'coordinates': self._find_unanalyzed_regions(mid_frame, regions_analyzed),
                            'description': 'Grid regions that received insufficient analysis'
                        }
                    ],
                    confidence=0.6
                )
                
                return FailureAnalysis(
                    failure_mode=FailureMode.UNDER_SEGMENTATION,
                    task_id=task_id,
                    trace_file=trace_file,
                    annotated_frame=annotated_frame,
                    contributing_factors=[
                        f"Only {len(regions_analyzed)} regions analyzed",
                        f"Grid size {grid_size} suggests ~{optimal_regions} regions optimal",
                        "Insufficient spatial decomposition"
                    ],
                    severity=0.5,
                    timestamp=datetime.datetime.now().isoformat()
                )
        
        return None
    
    def _analyze_over_segmentation(self, frames: List[Dict], metadata: Dict,
                                 task_id: str, trace_file: str) -> Optional[FailureAnalysis]:
        """Detect over-segmentation failure mode."""
        
        # Count micro-patterns vs macro structure
        micro_patterns = 0
        macro_patterns = 0
        
        for frame in frames:
            if 'pattern_analysis' in frame:
                for pattern in frame['pattern_analysis']:
                    size = pattern.get('size', 1)
                    if size <= 2:  # 1x1 or 2x2 patterns
                        micro_patterns += 1
                    elif size >= 9:  # 3x3+ patterns  
                        macro_patterns += 1
        
        total_patterns = micro_patterns + macro_patterns
        if total_patterns > 0:
            micro_ratio = micro_patterns / total_patterns
            
            if micro_ratio > 0.8 and macro_patterns < 2:  # >80% micro, <2 macro
                # Find frame showing excessive micro focus
                over_seg_tick = None
                for i, frame in enumerate(frames):
                    if 'pattern_analysis' in frame and len(frame['pattern_analysis']) > 5:
                        over_seg_tick = i
                        break
                
                if over_seg_tick is not None:
                    over_seg_frame = frames[over_seg_tick]
                    
                    annotated_frame = AnnotatedFrame(
                        tick=over_seg_tick,
                        grid_state=over_seg_frame.get('grid_state', []),
                        explanation=f"Over-segmentation: {micro_ratio:.1%} focus on micro-patterns, lost macro structure",
                        evidence_markers=[
                            {
                                'type': 'micro_focus',
                                'coordinates': self._find_micro_pattern_regions(over_seg_frame),
                                'description': 'Excessive focus on small patterns at expense of overall structure'
                            }
                        ],
                        confidence=0.7
                    )
                    
                    return FailureAnalysis(
                        failure_mode=FailureMode.OVER_SEGMENTATION,
                        task_id=task_id,
                        trace_file=trace_file,
                        annotated_frame=annotated_frame,
                        contributing_factors=[
                            f"{micro_ratio:.1%} of patterns were micro-patterns",
                            f"Only {macro_patterns} macro patterns detected",
                            "Lost sight of overall structure"
                        ],
                        severity=0.6,
                        timestamp=datetime.datetime.now().isoformat()
                    )
        
        return None
    
    def _find_hasty_fill_regions(self, frame: Dict) -> List[Tuple[int, int]]:
        """Find grid coordinates showing hasty fill behavior."""
        # Placeholder implementation - would need actual grid analysis
        return [(1, 1), (2, 2)]  # Mock coordinates
    
    def _find_size_mismatch_regions(self, frame: Dict, train_size: Tuple, test_size: Tuple) -> List[Tuple[int, int]]:
        """Find regions affected by size mismatch."""
        # Focus on boundary regions where size change would cause issues
        coords = []
        if test_size[0] > train_size[0]:  # Height increased
            coords.extend([(train_size[0], c) for c in range(min(test_size[1], 5))])
        if test_size[1] > train_size[1]:  # Width increased  
            coords.extend([(r, train_size[1]) for r in range(min(test_size[0], 5))])
        return coords
    
    def _find_distractor_regions(self, frame: Dict) -> List[Tuple[int, int]]:
        """Find regions containing distracting patterns."""
        return [(0, 0), (1, 0)]  # Mock coordinates
    
    def _find_unanalyzed_regions(self, frame: Dict, analyzed_regions: set) -> List[Tuple[int, int]]:
        """Find grid regions that weren't properly analyzed."""
        grid_state = frame.get('grid_state', [])
        if not grid_state:
            return []
        
        all_coords = [(r, c) for r in range(len(grid_state)) for c in range(len(grid_state[0]))]
        return [coord for coord in all_coords if coord not in analyzed_regions][:10]  # Limit to 10
    
    def _find_micro_pattern_regions(self, frame: Dict) -> List[Tuple[int, int]]:
        """Find regions with excessive micro-pattern focus."""
        return [(0, 0), (0, 1), (1, 0), (1, 1)]  # Mock 2x2 region
    
    def _check_pattern_success(self, frames: List[Dict]) -> bool:
        """Check if pattern appears to be working in given frames."""
        # Simple heuristic: progress indicators in frames
        success_indicators = 0
        for frame in frames:
            if frame.get('progress', 0) > 0.5 or 'success' in frame or 'correct' in frame:
                success_indicators += 1
        
        return success_indicators > len(frames) * 0.3
    
    def generate_failure_report(self, output_dir: str = "artifacts/failure_taxonomy") -> str:
        """Generate comprehensive failure taxonomy report."""
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Group analyses by failure mode
        failure_groups = {}
        for analysis in self.analysis_history:
            mode = analysis.failure_mode
            if mode not in failure_groups:
                failure_groups[mode] = []
            failure_groups[mode].append(analysis)
        
        # Generate report
        report_data = {
            'metadata': {
                'generated_at': datetime.datetime.now().isoformat(),
                'total_analyses': len(self.analysis_history),
                'unique_tasks': len(set(a.task_id for a in self.analysis_history)),
                'failure_modes_detected': [mode.value for mode in failure_groups.keys()],
            },
            'failure_modes': {},
            'representative_examples': {}
        }
        
        for mode, analyses in failure_groups.items():
            pattern_info = self.failure_patterns[mode]
            
            report_data['failure_modes'][mode.value] = {
                'description': pattern_info['description'],
                'total_instances': len(analyses),
                'average_severity': sum(a.severity for a in analyses) / len(analyses),
                'common_factors': self._extract_common_factors(analyses),
                'tasks_affected': [a.task_id for a in analyses]
            }
            
            # Find best representative example (highest confidence)
            best_example = max(analyses, key=lambda a: a.annotated_frame.confidence)
            report_data['representative_examples'][mode.value] = best_example.to_dict()
        
        # Write report
        report_file = Path(output_dir) / "failure_taxonomy_report.json"
        with open(report_file, 'w') as f:
            json.dump(report_data, f, indent=2)
        
        # Generate annotated frames for each failure mode
        self._export_annotated_frames(report_data['representative_examples'], output_dir)
        
        logger.info(f"Failure taxonomy report generated: {report_file}")
        return str(report_file)
    
    def _extract_common_factors(self, analyses: List[FailureAnalysis]) -> List[str]:
        """Extract commonly occurring contributing factors."""
        factor_counts = {}
        for analysis in analyses:
            for factor in analysis.contributing_factors:
                factor_counts[factor] = factor_counts.get(factor, 0) + 1
        
        # Return factors that appear in >50% of cases
        threshold = len(analyses) * 0.5
        return [factor for factor, count in factor_counts.items() if count >= threshold]
    
    def _export_annotated_frames(self, examples: Dict, output_dir: str):
        """Export visual representations of annotated frames."""
        frames_dir = Path(output_dir) / "annotated_frames"
        frames_dir.mkdir(exist_ok=True)
        
        for mode_name, example_data in examples.items():
            frame_data = example_data['annotated_frame']
            
            # Export frame metadata
            frame_file = frames_dir / f"{mode_name}_frame.json"
            with open(frame_file, 'w') as f:
                json.dump(frame_data, f, indent=2)
            
            logger.info(f"Exported annotated frame: {frame_file}")

def create_failure_analyzer() -> FailureTaxonomyAnalyzer:
    """Factory function to create configured failure analyzer."""
    return FailureTaxonomyAnalyzer()

# CLI interface for standalone usage
if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze LLM traces for failure modes")
    parser.add_argument("trace_file", help="Path to trace JSON file")
    parser.add_argument("--task-id", default="unknown", help="Task identifier") 
    parser.add_argument("--output-dir", default="artifacts/failure_taxonomy", help="Output directory")
    
    args = parser.parse_args()
    
    analyzer = create_failure_analyzer()
    
    try:
        with open(args.trace_file, 'r') as f:
            trace_data = json.load(f)
        
        analyses = analyzer.analyze_trace(trace_data, args.task_id, args.trace_file)
        
        print(f"Found {len(analyses)} failure mode instances:")
        for analysis in analyses:
            print(f"  - {analysis.failure_mode.value}: severity {analysis.severity:.2f}")
        
        report_file = analyzer.generate_failure_report(args.output_dir)
        print(f"Report generated: {report_file}")
        
    except Exception as e:
        print(f"Error analyzing trace: {e}")
        sys.exit(1)