#!/usr/bin/env python3
"""
Performance Metrics Collection System for ARC Evaluation
=======================================================

Collects comprehensive performance metrics for ARC model evaluation:
- Accuracy: Task success rate and correctness measures
- Attempts: Number of solution attempts per task
- Cost: Multi-dimensional cost tracking (time, monetary, energy)
- ECE: Expected Calibration Error for confidence calibration
- Dominance: Computational advantage/fairness metrics
- Latency: Response time percentiles and distributions

Usage:
    python metrics_collector.py --collect traces/curated/ --output evaluation/metrics.json
    python metrics_collector.py --analyze evaluation/metrics.json --report evaluation/metrics_report.html
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, NamedTuple, Union
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import time
import hashlib
from datetime import datetime, timezone
from collections import defaultdict
import logging
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class TaskMetrics:
    """Metrics for a single task evaluation"""
    task_id: str
    accuracy: float  # 0.0 to 1.0
    attempts: int
    cost_time_ms: float
    cost_monetary: float  # In arbitrary units
    cost_energy: float  # In arbitrary units
    expected_calibration_error: float
    brier_score: float
    dominance_score: float
    response_time_p50: float
    response_time_p95: float
    response_time_p99: float
    confidence_scores: List[float]  # Model confidence for each attempt
    correctness_sequence: List[bool]  # Correctness for each attempt
    timestamps: List[float]  # Timestamps for each attempt
    metadata: Dict[str, Any]

@dataclass
class AggregatedMetrics:
    """Aggregated metrics across multiple tasks"""
    n_tasks: int
    mean_accuracy: float
    std_accuracy: float
    mean_attempts: float
    std_attempts: float
    total_cost_time: float
    total_cost_monetary: float
    total_cost_energy: float
    mean_cost_per_task_time: float
    mean_cost_per_task_monetary: float
    mean_cost_per_task_energy: float
    overall_ece: float
    overall_brier: float
    mean_dominance: float
    max_dominance: float
    latency_distribution: Dict[str, float]  # percentiles
    calibration_curve: Dict[str, List[float]]  # confidence bins and accuracies

class MetricsCollector:
    """Collects and analyzes performance metrics from ARC evaluations"""
    
    def __init__(self):
        self.task_metrics: List[TaskMetrics] = []
        self.collection_metadata = {
            "collection_start": None,
            "collection_end": None,
            "version": "1.0"
        }
        
    def collect_from_trace(self, trace_path: Path) -> TaskMetrics:
        """Collect metrics from a single trace file"""
        with open(trace_path) as f:
            trace_data = json.load(f)
            
        meta = trace_data.get('meta', {})
        timeline = trace_data.get('timeline', [])
        
        # Extract basic info
        task_id = meta.get('task_id', trace_path.stem)
        
        # Analyze timeline for attempts and performance
        attempts = len([frame for frame in timeline if frame.get('type') == 'solution_attempt'])
        
        # Compute accuracy (simplified - in practice would compare against ground truth)
        correctness_sequence = []
        confidence_scores = []
        timestamps = []
        
        for frame in timeline:
            if frame.get('type') == 'solution_attempt':
                # Extract confidence if available
                confidence = frame.get('confidence', 0.5)
                confidence_scores.append(confidence)
                
                # Extract timestamp
                timestamp = frame.get('timestamp', time.time())
                timestamps.append(timestamp)
                
                # Determine correctness (simplified heuristic)
                is_correct = frame.get('is_correct', False)
                correctness_sequence.append(is_correct)
                
        # Overall accuracy is whether any attempt was correct
        accuracy = float(any(correctness_sequence)) if correctness_sequence else 0.0
        
        # Compute costs
        duration_ticks = meta.get('duration_ticks', 0)
        cost_time_ms = duration_ticks * 16.67  # Assuming 60 FPS
        
        # Simplified cost model
        cost_monetary = cost_time_ms * 0.001 + attempts * 0.1  # Time cost + attempt cost
        cost_energy = cost_time_ms * 0.0001  # Energy proportional to time
        
        # Compute calibration metrics
        ece, brier = self._compute_calibration_metrics(confidence_scores, correctness_sequence)
        
        # Compute dominance score (should be 0 for fair comparison)
        dominance_score = self._compute_dominance_score(meta, timeline)
        
        # Compute latency metrics
        if timestamps:
            response_times = np.diff(timestamps) * 1000  # Convert to ms
            response_times = response_times[response_times > 0]  # Filter invalid times
            
            if len(response_times) > 0:
                response_time_p50 = float(np.percentile(response_times, 50))
                response_time_p95 = float(np.percentile(response_times, 95))
                response_time_p99 = float(np.percentile(response_times, 99))
            else:
                response_time_p50 = response_time_p95 = response_time_p99 = cost_time_ms
        else:
            response_time_p50 = response_time_p95 = response_time_p99 = cost_time_ms
            
        return TaskMetrics(
            task_id=task_id,
            accuracy=accuracy,
            attempts=attempts,
            cost_time_ms=cost_time_ms,
            cost_monetary=cost_monetary,
            cost_energy=cost_energy,
            expected_calibration_error=ece,
            brier_score=brier,
            dominance_score=dominance_score,
            response_time_p50=response_time_p50,
            response_time_p95=response_time_p95,
            response_time_p99=response_time_p99,
            confidence_scores=confidence_scores,
            correctness_sequence=correctness_sequence,
            timestamps=timestamps,
            metadata=meta
        )
        
    def _compute_calibration_metrics(self, confidence_scores: List[float], 
                                   correctness_sequence: List[bool]) -> Tuple[float, float]:
        """Compute Expected Calibration Error and Brier score"""
        if not confidence_scores or not correctness_sequence:
            return 0.0, 0.0
            
        confidence_scores = np.array(confidence_scores)
        correctness_sequence = np.array(correctness_sequence, dtype=float)
        
        # Ensure same length
        min_len = min(len(confidence_scores), len(correctness_sequence))
        confidence_scores = confidence_scores[:min_len]
        correctness_sequence = correctness_sequence[:min_len]
        
        # Compute Brier score
        brier_score = float(np.mean((confidence_scores - correctness_sequence) ** 2))
        
        # Compute Expected Calibration Error
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0.0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find predictions in this bin
            in_bin = (confidence_scores > bin_lower) & (confidence_scores <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                # Accuracy in this bin
                accuracy_in_bin = correctness_sequence[in_bin].mean()
                # Average confidence in this bin
                avg_confidence_in_bin = confidence_scores[in_bin].mean()
                # Add to ECE
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                
        return float(ece), brier_score
        
    def _compute_dominance_score(self, meta: Dict[str, Any], 
                               timeline: List[Dict[str, Any]]) -> float:
        """Compute dominance score (unfair computational advantage)"""
        # In a fair evaluation, dominance should be exactly 0
        # This is a placeholder - real implementation would compare resource usage
        
        # Check for any obvious unfair advantages
        dominance = 0.0
        
        # Check for excessive resource allocation
        gc_threshold = meta.get('gc_threshold', 1000)
        if gc_threshold > 2000:  # Arbitrary fairness threshold
            dominance += 0.01  # Small penalty for excessive memory
            
        # Check for timing advantages
        duration_ticks = meta.get('duration_ticks', 0)
        if duration_ticks < 10 and len(timeline) > 5:  # Suspiciously fast
            dominance += 0.02
            
        # In practice, this would involve detailed resource accounting
        return dominance
        
    def collect_from_directory(self, traces_dir: Path) -> None:
        """Collect metrics from all traces in a directory"""
        logger.info(f"Collecting metrics from {traces_dir}")
        self.collection_metadata["collection_start"] = datetime.now(timezone.utc).isoformat()
        
        trace_files = list(traces_dir.glob("*.json"))
        
        # Skip manifest files
        trace_files = [f for f in trace_files if not f.name.endswith("manifest.json")]
        
        logger.info(f"Found {len(trace_files)} trace files")
        
        for trace_file in trace_files:
            try:
                metrics = self.collect_from_trace(trace_file)
                self.task_metrics.append(metrics)
                logger.debug(f"Collected metrics from {trace_file.name}")
            except Exception as e:
                logger.error(f"Failed to collect metrics from {trace_file.name}: {e}")
                
        self.collection_metadata["collection_end"] = datetime.now(timezone.utc).isoformat()
        logger.info(f"Collected metrics from {len(self.task_metrics)} tasks")
        
    def compute_aggregated_metrics(self) -> AggregatedMetrics:
        """Compute aggregated metrics across all tasks"""
        if not self.task_metrics:
            raise ValueError("No task metrics available")
            
        n_tasks = len(self.task_metrics)
        
        # Basic statistics
        accuracies = [m.accuracy for m in self.task_metrics]
        attempts = [m.attempts for m in self.task_metrics]
        
        mean_accuracy = float(np.mean(accuracies))
        std_accuracy = float(np.std(accuracies))
        mean_attempts = float(np.mean(attempts))
        std_attempts = float(np.std(attempts))
        
        # Cost aggregation
        total_cost_time = sum(m.cost_time_ms for m in self.task_metrics)
        total_cost_monetary = sum(m.cost_monetary for m in self.task_metrics)
        total_cost_energy = sum(m.cost_energy for m in self.task_metrics)
        
        mean_cost_per_task_time = total_cost_time / n_tasks
        mean_cost_per_task_monetary = total_cost_monetary / n_tasks
        mean_cost_per_task_energy = total_cost_energy / n_tasks
        
        # Overall calibration metrics
        all_confidence_scores = []
        all_correctness = []
        
        for metrics in self.task_metrics:
            all_confidence_scores.extend(metrics.confidence_scores)
            all_correctness.extend(metrics.correctness_sequence)
            
        if all_confidence_scores and all_correctness:
            overall_ece, overall_brier = self._compute_calibration_metrics(
                all_confidence_scores, all_correctness
            )
        else:
            overall_ece, overall_brier = 0.0, 0.0
            
        # Dominance statistics
        dominance_scores = [m.dominance_score for m in self.task_metrics]
        mean_dominance = float(np.mean(dominance_scores))
        max_dominance = float(np.max(np.abs(dominance_scores)))
        
        # Latency distribution
        all_p50 = [m.response_time_p50 for m in self.task_metrics]
        all_p95 = [m.response_time_p95 for m in self.task_metrics]
        all_p99 = [m.response_time_p99 for m in self.task_metrics]
        
        latency_distribution = {
            "p50_mean": float(np.mean(all_p50)),
            "p50_std": float(np.std(all_p50)),
            "p95_mean": float(np.mean(all_p95)),
            "p95_std": float(np.std(all_p95)),
            "p99_mean": float(np.mean(all_p99)),
            "p99_std": float(np.std(all_p99))
        }
        
        # Calibration curve
        calibration_curve = self._compute_calibration_curve(all_confidence_scores, all_correctness)
        
        return AggregatedMetrics(
            n_tasks=n_tasks,
            mean_accuracy=mean_accuracy,
            std_accuracy=std_accuracy,
            mean_attempts=mean_attempts,
            std_attempts=std_attempts,
            total_cost_time=total_cost_time,
            total_cost_monetary=total_cost_monetary,
            total_cost_energy=total_cost_energy,
            mean_cost_per_task_time=mean_cost_per_task_time,
            mean_cost_per_task_monetary=mean_cost_per_task_monetary,
            mean_cost_per_task_energy=mean_cost_per_task_energy,
            overall_ece=overall_ece,
            overall_brier=overall_brier,
            mean_dominance=mean_dominance,
            max_dominance=max_dominance,
            latency_distribution=latency_distribution,
            calibration_curve=calibration_curve
        )
        
    def _compute_calibration_curve(self, confidence_scores: List[float], 
                                 correctness_sequence: List[bool]) -> Dict[str, List[float]]:
        """Compute calibration curve for reliability diagram"""
        if not confidence_scores or not correctness_sequence:
            return {"bin_centers": [], "accuracies": [], "counts": []}
            
        confidence_scores = np.array(confidence_scores)
        correctness_sequence = np.array(correctness_sequence, dtype=float)
        
        n_bins = 10
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_centers = []
        accuracies = []
        counts = []
        
        for i in range(n_bins):
            bin_lower = bin_boundaries[i]
            bin_upper = bin_boundaries[i + 1]
            
            in_bin = (confidence_scores >= bin_lower) & (confidence_scores < bin_upper)
            if i == n_bins - 1:  # Include upper boundary for last bin
                in_bin = (confidence_scores >= bin_lower) & (confidence_scores <= bin_upper)
                
            count = np.sum(in_bin)
            
            if count > 0:
                bin_center = (bin_lower + bin_upper) / 2
                accuracy = np.mean(correctness_sequence[in_bin])
                
                bin_centers.append(bin_center)
                accuracies.append(accuracy)
                counts.append(int(count))
                
        return {
            "bin_centers": bin_centers,
            "accuracies": accuracies,
            "counts": counts
        }
        
    def save_metrics(self, output_path: Path) -> None:
        """Save collected metrics to JSON file"""
        aggregated = self.compute_aggregated_metrics()
        
        data = {
            "collection_metadata": self.collection_metadata,
            "aggregated_metrics": asdict(aggregated),
            "individual_metrics": [asdict(m) for m in self.task_metrics]
        }
        
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
            
        logger.info(f"Metrics saved to {output_path}")
        
    def load_metrics(self, metrics_path: Path) -> None:
        """Load metrics from JSON file"""
        with open(metrics_path) as f:
            data = json.load(f)
            
        self.collection_metadata = data.get("collection_metadata", {})
        
        individual_metrics = data.get("individual_metrics", [])
        self.task_metrics = []
        
        for metrics_data in individual_metrics:
            self.task_metrics.append(TaskMetrics(**metrics_data))
            
        logger.info(f"Loaded metrics for {len(self.task_metrics)} tasks")
        
    def generate_metrics_report(self, output_path: Path) -> None:
        """Generate comprehensive metrics report"""
        if not self.task_metrics:
            raise ValueError("No metrics available")
            
        aggregated = self.compute_aggregated_metrics()
        
        # Create HTML report
        html_content = self._create_html_report(aggregated)
        
        with open(output_path, 'w') as f:
            f.write(html_content)
            
        logger.info(f"Metrics report generated: {output_path}")
        
        # Create plots
        plots_dir = output_path.parent / "plots"
        self._create_metrics_plots(plots_dir)
        
    def _create_html_report(self, aggregated: AggregatedMetrics) -> str:
        """Create HTML report content"""
        html = f"""
<!DOCTYPE html>
<html>
<head>
    <title>ARC Evaluation Metrics Report</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; }}
        .metric {{ margin: 10px 0; }}
        .section {{ margin: 30px 0; }}
        .critical {{ color: red; font-weight: bold; }}
        .warning {{ color: orange; font-weight: bold; }}
        .good {{ color: green; font-weight: bold; }}
        table {{ border-collapse: collapse; width: 100%; }}
        th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
        th {{ background-color: #f2f2f2; }}
    </style>
</head>
<body>
    <h1>ARC Evaluation Metrics Report</h1>
    <p>Generated: {datetime.now().isoformat()}</p>
    
    <div class="section">
        <h2>Summary</h2>
        <div class="metric">Tasks Evaluated: {aggregated.n_tasks}</div>
        <div class="metric">Mean Accuracy: {aggregated.mean_accuracy:.3f} ± {aggregated.std_accuracy:.3f}</div>
        <div class="metric">Mean Attempts: {aggregated.mean_attempts:.1f} ± {aggregated.std_attempts:.1f}</div>
        <div class="metric">Overall ECE: {aggregated.overall_ece:.4f}</div>
        <div class="metric">Overall Brier Score: {aggregated.overall_brier:.4f}</div>
        <div class="metric">Max Dominance: <span class="{'good' if aggregated.max_dominance < 0.001 else 'critical'}">{aggregated.max_dominance:.6f}</span></div>
    </div>
    
    <div class="section">
        <h2>Cost Analysis</h2>
        <div class="metric">Total Time: {aggregated.total_cost_time:.0f} ms</div>
        <div class="metric">Mean Time per Task: {aggregated.mean_cost_per_task_time:.0f} ms</div>
        <div class="metric">Total Monetary Cost: {aggregated.total_cost_monetary:.2f} units</div>
        <div class="metric">Total Energy Cost: {aggregated.total_cost_energy:.4f} units</div>
    </div>
    
    <div class="section">
        <h2>Latency Distribution</h2>
        <div class="metric">P50 Response Time: {aggregated.latency_distribution['p50_mean']:.1f} ± {aggregated.latency_distribution['p50_std']:.1f} ms</div>
        <div class="metric">P95 Response Time: {aggregated.latency_distribution['p95_mean']:.1f} ± {aggregated.latency_distribution['p95_std']:.1f} ms</div>
        <div class="metric">P99 Response Time: {aggregated.latency_distribution['p99_mean']:.1f} ± {aggregated.latency_distribution['p99_std']:.1f} ms</div>
    </div>
    
    <div class="section">
        <h2>Quality Gates</h2>
        <table>
            <tr><th>Metric</th><th>Value</th><th>Threshold</th><th>Status</th></tr>
            <tr><td>Max Dominance</td><td>{aggregated.max_dominance:.6f}</td><td>&lt; 0.001</td><td class="{'good' if aggregated.max_dominance < 0.001 else 'critical'}">{'PASS' if aggregated.max_dominance < 0.001 else 'FAIL'}</td></tr>
            <tr><td>ECE</td><td>{aggregated.overall_ece:.4f}</td><td>&lt; 0.03</td><td class="{'good' if aggregated.overall_ece < 0.03 else 'warning'}">{'PASS' if aggregated.overall_ece < 0.03 else 'WARN'}</td></tr>
            <tr><td>Brier Score</td><td>{aggregated.overall_brier:.4f}</td><td>&lt; 0.12</td><td class="{'good' if aggregated.overall_brier < 0.12 else 'warning'}">{'PASS' if aggregated.overall_brier < 0.12 else 'WARN'}</td></tr>
        </table>
    </div>
    
</body>
</html>
"""
        return html
        
    def _create_metrics_plots(self, plots_dir: Path) -> None:
        """Create visualization plots for metrics"""
        plots_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot 1: Accuracy distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        accuracies = [m.accuracy for m in self.task_metrics]
        ax.hist(accuracies, bins=20, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Accuracy')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Task Accuracies')
        ax.axvline(np.mean(accuracies), color='red', linestyle='--', label=f'Mean: {np.mean(accuracies):.3f}')
        ax.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / 'accuracy_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Cost vs Accuracy
        fig, ax = plt.subplots(figsize=(8, 6))
        costs = [m.cost_time_ms for m in self.task_metrics]
        accuracies = [m.accuracy for m in self.task_metrics]
        ax.scatter(costs, accuracies, alpha=0.6)
        ax.set_xlabel('Cost (ms)')
        ax.set_ylabel('Accuracy')
        ax.set_title('Cost vs Accuracy')
        
        # Add trend line
        if len(costs) > 1:
            z = np.polyfit(costs, accuracies, 1)
            p = np.poly1d(z)
            ax.plot(costs, p(costs), "r--", alpha=0.8)
            
        plt.tight_layout()
        plt.savefig(plots_dir / 'cost_vs_accuracy.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # Plot 3: Calibration curve
        aggregated = self.compute_aggregated_metrics()
        cal_curve = aggregated.calibration_curve
        
        if cal_curve['bin_centers']:
            fig, ax = plt.subplots(figsize=(8, 8))
            
            # Perfect calibration line
            ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
            
            # Actual calibration
            ax.scatter(cal_curve['bin_centers'], cal_curve['accuracies'], 
                      s=[c*10 for c in cal_curve['counts']], alpha=0.7, label='Observed')
            
            ax.set_xlabel('Mean Predicted Probability')
            ax.set_ylabel('Fraction of Positives')
            ax.set_title('Calibration Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(plots_dir / 'calibration_curve.png', dpi=150, bbox_inches='tight')
            plt.close()
            
        logger.info(f"Metrics plots saved to {plots_dir}")

def main():
    parser = argparse.ArgumentParser(description="Performance Metrics Collection")
    parser.add_argument("--collect", type=Path, help="Directory containing trace files")
    parser.add_argument("--analyze", type=Path, help="Existing metrics file to analyze")
    parser.add_argument("--output", type=Path, default="evaluation/metrics.json", help="Output metrics file")
    parser.add_argument("--report", type=Path, help="Generate HTML report")
    
    args = parser.parse_args()
    
    collector = MetricsCollector()
    
    if args.collect:
        # Collect metrics from traces
        collector.collect_from_directory(args.collect)
        collector.save_metrics(args.output)
        
        # Print summary
        if collector.task_metrics:
            aggregated = collector.compute_aggregated_metrics()
            
            print("\n" + "="*60)
            print("PERFORMANCE METRICS SUMMARY")
            print("="*60)
            print(f"Tasks: {aggregated.n_tasks}")
            print(f"Mean Accuracy: {aggregated.mean_accuracy:.3f} ± {aggregated.std_accuracy:.3f}")
            print(f"Mean Attempts: {aggregated.mean_attempts:.1f} ± {aggregated.std_attempts:.1f}")
            print(f"Total Cost (Time): {aggregated.total_cost_time:.0f} ms")
            print(f"Mean Cost per Task: {aggregated.mean_cost_per_task_time:.0f} ms")
            print(f"Overall ECE: {aggregated.overall_ece:.4f}")
            print(f"Overall Brier: {aggregated.overall_brier:.4f}")
            print(f"Max Dominance: {aggregated.max_dominance:.6f} {'✓' if aggregated.max_dominance < 0.001 else '✗'}")
            print(f"P95 Latency: {aggregated.latency_distribution['p95_mean']:.1f} ms")
            
    elif args.analyze:
        # Analyze existing metrics
        collector.load_metrics(args.analyze)
        
    if args.report and collector.task_metrics:
        # Generate report
        collector.generate_metrics_report(args.report)
        print(f"Report generated: {args.report}")

if __name__ == "__main__":
    main()